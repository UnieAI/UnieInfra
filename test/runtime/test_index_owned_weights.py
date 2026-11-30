"""Index-authoritative tensor loading for overlay checkpoints.

An overlay checkpoint keeps the original shards and adds a shard with updated
copies of a few tensors; ``model.safetensors.index.json`` points those names at
the new shard. The safetensors iterators must take each tensor only from the
shard the index assigns it to (the stale copy in the original shard is skipped),
so a model loader that rejects duplicate names still loads the checkpoint.
"""

import json
import os
import sys
import tempfile

# CI Registration (parsed via AST, runtime no-op)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, suite="runtime-1gpu")

import torch
from safetensors.torch import save_file

from tokenspeed.runtime.model_loader.weight_utils import (
    safetensors_filtered_weights_iterator,
    safetensors_index_owners,
    safetensors_weights_iterator,
)


def _overlay_checkpoint(tmpdir: str) -> tuple[list[str], dict[str, torch.Tensor]]:
    """Original shard with a, b, c; overlay shard with a new b; index: b -> overlay."""
    base = os.path.join(tmpdir, "model-00001-of-00001.safetensors")
    overlay = os.path.join(tmpdir, "model-overlay.safetensors")
    a, b_old, c = torch.zeros(4), torch.ones(4), torch.full((2, 2), 3.0)
    b_new = torch.full((4,), 7.0)
    save_file({"a": a, "b": b_old, "c": c}, base)
    save_file({"b": b_new}, overlay)
    weight_map = {
        "a": os.path.basename(base),
        "b": os.path.basename(overlay),
        "c": os.path.basename(base),
    }
    with open(os.path.join(tmpdir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return sorted([base, overlay]), {"a": a, "b": b_new, "c": c}


def _collect(iterator) -> dict[str, list[torch.Tensor]]:
    seen: dict[str, list[torch.Tensor]] = {}
    for name, tensor in iterator:
        seen.setdefault(name, []).append(tensor.clone())
    return seen


def _assert_overlay_loaded(seen, expected):
    assert sorted(seen) == sorted(expected)
    for name, tensors in seen.items():
        assert len(tensors) == 1, f"{name} yielded {len(tensors)} times"
        torch.testing.assert_close(tensors[0], expected[name], rtol=0, atol=0)


def test_index_owners_map_names_to_shard_paths():
    with tempfile.TemporaryDirectory() as tmpdir:
        files, _ = _overlay_checkpoint(tmpdir)
        owners = safetensors_index_owners(tmpdir, "model.safetensors.index.json")
        assert owners["b"] == os.path.join(tmpdir, "model-overlay.safetensors")
        assert owners["a"] == owners["c"] == files[0]
        assert safetensors_index_owners(tmpdir, "missing.index.json") is None


def test_full_file_iterator_takes_each_tensor_from_its_indexed_shard():
    with tempfile.TemporaryDirectory() as tmpdir:
        files, expected = _overlay_checkpoint(tmpdir)
        owners = safetensors_index_owners(tmpdir, "model.safetensors.index.json")
        seen = _collect(
            safetensors_weights_iterator(
                files,
                local_rank=0,
                local_world_size=1,
                shared_weight_name_filter=None,
                index_owners=owners,
            )
        )
        _assert_overlay_loaded(seen, expected)


def test_filtered_iterator_takes_each_tensor_from_its_indexed_shard():
    with tempfile.TemporaryDirectory() as tmpdir:
        files, expected = _overlay_checkpoint(tmpdir)
        owners = safetensors_index_owners(tmpdir, "model.safetensors.index.json")
        seen = _collect(
            safetensors_filtered_weights_iterator(
                files,
                lambda name: name != "c",
                local_rank=0,
                local_world_size=1,
                shared_weight_name_filter=None,
                index_owners=owners,
            )
        )
        del expected["c"]
        _assert_overlay_loaded(seen, expected)


def test_without_index_every_copy_is_yielded():
    with tempfile.TemporaryDirectory() as tmpdir:
        files, _ = _overlay_checkpoint(tmpdir)
        seen = _collect(
            safetensors_weights_iterator(
                files,
                local_rank=0,
                local_world_size=1,
                shared_weight_name_filter=None,
                index_owners=None,
            )
        )
        assert len(seen["b"]) == 2


def test_name_dropped_from_index_is_skipped_in_indexed_shards():
    """Removing a name from the index removes the tensor (e.g. a dropped scale)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        files, expected = _overlay_checkpoint(tmpdir)
        index = os.path.join(tmpdir, "model.safetensors.index.json")
        meta = json.load(open(index))
        del meta["weight_map"]["c"]
        json.dump(meta, open(index, "w"))
        owners = safetensors_index_owners(tmpdir, "model.safetensors.index.json")
        seen = _collect(
            safetensors_weights_iterator(
                files,
                local_rank=0,
                local_world_size=1,
                shared_weight_name_filter=None,
                index_owners=owners,
            )
        )
        del expected["c"]
        _assert_overlay_loaded(seen, expected)


def test_shards_absent_from_index_keep_all_tensors():
    with tempfile.TemporaryDirectory() as tmpdir:
        files, _ = _overlay_checkpoint(tmpdir)
        extra = os.path.join(tmpdir, "extra.safetensors")
        save_file({"z": torch.ones(1)}, extra)
        owners = safetensors_index_owners(tmpdir, "model.safetensors.index.json")
        seen = _collect(
            safetensors_weights_iterator(
                sorted(files + [extra]),
                local_rank=0,
                local_world_size=1,
                shared_weight_name_filter=None,
                index_owners=owners,
            )
        )
        assert len(seen["z"]) == 1 and len(seen["b"]) == 1
