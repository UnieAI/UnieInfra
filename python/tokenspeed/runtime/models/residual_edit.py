"""Model-agnostic residual-stream editing and activation taps (research knobs).

TOKENSPEED_RESIDUAL_PROJECT=<file.safetensors> edits the residual stream at every
decoder-layer input:  h <- h - alpha_l (h D_l^T) D_l + gate * steer_l
Tables: ``directions`` [L, H] or [L, K, H] (orthonormal rows), ``alpha`` [L], optional
``steer`` [L, H] and an optional CAST-style gate (``cond`` [L, H], ``cond_theta`` [L],
``cond_tau`` [L], ``cond_mask`` [L]): at layers with mask 1 the per-token gate becomes
sigmoid((h . cond_l - theta_l) / tau_l); it starts at 1 each forward and multiplies steer.
Values live in fixed device buffers that CUDA graphs read; eager forwards re-read the
file when its mtime changes, so knobs can be swept without a restart (shapes fixed).

TOKENSPEED_ACT_DUMP=<dir> saves, for every eager single-request prefill on rank 0, the
residual of the last prompt token at each layer input ([L, H] per file).

Hidden states may be [T, H] or [T, S, H] (S parallel streams, e.g. hyper-connections);
directions are applied per stream and the gate scores the stream mean.
"""

from __future__ import annotations

import logging
import os

import safetensors.torch
import torch

logger = logging.getLogger(__name__)


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


class ResidualEditor:
    def __init__(self, path: str | None):
        self.path = path
        self.mtime: float | None = None
        self.t: dict[str, torch.Tensor] = {}
        self.gate: torch.Tensor | None = None

    @property
    def active(self) -> bool:
        return self.path is not None

    def refresh(self, device: torch.device) -> None:
        if self.path is None or _capturing():
            return
        mtime = os.stat(self.path).st_mtime
        if mtime == self.mtime:
            return
        tab = safetensors.torch.load_file(self.path)
        d = tab["directions"].float()
        d = d.reshape(d.shape[0], -1, d.shape[-1])
        L, H = d.shape[0], d.shape[-1]
        new = {
            "directions": d,
            "alpha": tab["alpha"].float(),
            "steer": tab["steer"].float() if "steer" in tab else torch.zeros(L, H),
            "cond": tab["cond"].float() if "cond" in tab else torch.zeros(L, H),
            "cond_theta": (
                tab["cond_theta"].float() if "cond_theta" in tab else torch.zeros(L)
            ),
            "cond_tau": tab["cond_tau"].float() if "cond_tau" in tab else torch.ones(L),
            "cond_mask": (
                tab["cond_mask"].float() if "cond_mask" in tab else torch.zeros(L)
            ),
        }
        if not self.t:
            self.t = {k: v.to(device) for k, v in new.items()}
        else:
            for k, v in new.items():
                self.t[k].copy_(v)
        self.mtime = mtime
        logger.info(
            f"Residual edit reloaded from {self.path}: alpha={new['alpha'].tolist()}"
        )

    def delta(self, layer_id: int, hidden: torch.Tensor) -> torch.Tensor | None:
        """Return the additive edit for ``hidden`` (same shape/dtype), or None if inactive."""
        if not self.t:
            return None
        t = self.t
        h = hidden.float()
        h3 = h if h.dim() == 3 else h.unsqueeze(1)
        if layer_id == 0 or self.gate is None or self.gate.shape[0] != h3.shape[0]:
            self.gate = torch.ones(h3.shape[0], 1, 1, device=h.device)
        score = (
            (h3.mean(dim=1, keepdim=True) @ t["cond"][layer_id].unsqueeze(-1))
            .squeeze(-1)
            .unsqueeze(-1)
        )
        g = torch.sigmoid((score - t["cond_theta"][layer_id]) / t["cond_tau"][layer_id])
        m = t["cond_mask"][layer_id]
        self.gate = m * g + (1 - m) * self.gate  # branch-free so graphs follow reloads
        d = t["directions"][layer_id]
        out = (
            -((h3 @ d.T) * t["alpha"][layer_id]) @ d + self.gate * t["steer"][layer_id]
        )
        return out.reshape(hidden.shape).to(hidden.dtype)


class ActDump:
    def __init__(self, path: str | None):
        self.path = path
        self.rows: dict[int, torch.Tensor] = {}
        self.count = 0

    def tap(self, layer_id: int, hidden: torch.Tensor, ctx, num_layers: int) -> None:
        if self.path is None:
            return
        mode = ctx.forward_mode
        if (
            mode is None
            or not mode.is_extend()
            or ctx.num_extends != 1
            or hidden.shape[0] == 0
            or _capturing()
            or (
                torch.distributed.is_initialized() and torch.distributed.get_rank() != 0
            )
        ):
            return
        last = hidden[-1].float()
        self.rows[layer_id] = (last.mean(dim=0) if last.dim() == 2 else last).cpu()
        if len(self.rows) == num_layers:
            os.makedirs(self.path, exist_ok=True)
            stacked = torch.stack([self.rows[k] for k in sorted(self.rows)])
            torch.save(
                stacked, os.path.join(self.path, f"{os.getpid()}-{self.count:06d}.pt")
            )
            self.count += 1
            self.rows.clear()


RESIDUAL_EDIT = ResidualEditor(os.environ.get("TOKENSPEED_RESIDUAL_PROJECT") or None)
ACT_DUMP = ActDump(os.environ.get("TOKENSPEED_ACT_DUMP") or None)
