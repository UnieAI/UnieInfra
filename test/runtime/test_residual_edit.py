# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
import time

import safetensors.torch
import torch

from tokenspeed.runtime.models.residual_edit import ResidualEditor


def _write(path, **tables):
    safetensors.torch.save_file({k: v.contiguous() for k, v in tables.items()}, path)


def test_projection_and_steer(tmp_path):
    p = str(tmp_path / "edit.safetensors")
    d = torch.zeros(2, 1, 4)
    d[:, 0, 0] = 1.0
    steer = torch.zeros(2, 4)
    steer[1] = 0.5
    _write(p, directions=d, alpha=torch.ones(2), steer=steer)
    ed = ResidualEditor(p)
    ed.refresh(torch.device("cpu"))
    h = torch.tensor([[2.0, 1.0, 1.0, 1.0]])
    # Layer 0: remove the e0 component, no steer.
    assert torch.allclose(h + ed.delta(0, h), torch.tensor([[0.0, 1.0, 1.0, 1.0]]))
    # Layer 1: remove e0 and add 0.5 everywhere (gate defaults to 1).
    assert torch.allclose(h + ed.delta(1, h), torch.tensor([[0.5, 1.5, 1.5, 1.5]]))


def test_conditional_gate(tmp_path):
    p = str(tmp_path / "edit.safetensors")
    cond = torch.zeros(2, 4)
    cond[0, 3] = 1.0
    steer = torch.zeros(2, 4)
    steer[1] = 1.0
    _write(
        p,
        directions=torch.zeros(2, 1, 4),
        alpha=torch.zeros(2),
        steer=steer,
        cond=cond,
        cond_theta=torch.zeros(2),
        cond_tau=torch.full((2,), 0.01),
        cond_mask=torch.tensor([1.0, 0.0]),
    )
    ed = ResidualEditor(p)
    ed.refresh(torch.device("cpu"))
    on = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    off = torch.tensor([[0.0, 0.0, 0.0, -1.0]])
    # The gate is set at layer 0 and scales the steer at later layers.
    ed.delta(0, on)
    assert torch.allclose(ed.delta(1, on), torch.ones(1, 4), atol=1e-4)
    ed.delta(0, off)
    assert torch.allclose(ed.delta(1, off), torch.zeros(1, 4), atol=1e-4)


def test_hot_reload_keeps_buffers(tmp_path):
    p = str(tmp_path / "edit.safetensors")
    _write(p, directions=torch.zeros(2, 1, 4), alpha=torch.zeros(2))
    ed = ResidualEditor(p)
    ed.refresh(torch.device("cpu"))
    buf = ed.t["steer"]
    _write(
        p, directions=torch.zeros(2, 1, 4), alpha=torch.zeros(2), steer=torch.ones(2, 4)
    )
    os.utime(p, (time.time() + 5, time.time() + 5))
    ed.refresh(torch.device("cpu"))
    assert ed.t["steer"] is buf and torch.all(buf == 1)


def test_inactive_without_path():
    ed = ResidualEditor(None)
    ed.refresh(torch.device("cpu"))
    assert not ed.active and ed.delta(0, torch.ones(1, 4)) is None
