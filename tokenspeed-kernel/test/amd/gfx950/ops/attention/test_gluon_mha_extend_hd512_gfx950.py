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
"""Head dim 512 Gluon extend (Gemma 4 full-attention layers): selection, results
against an FP32 reference over ragged mixed batches, the LSE, and the refusals."""

from __future__ import annotations

import math

import pytest
import torch
from utils import is_amd, is_cdna4

DEVICE = "cuda"
PAGE = 64
HEAD_DIM = 512
HD512_KERNEL = "gluon_mha_extend_hd512_gfx950"

pytestmark = pytest.mark.skipif(
    not (is_amd() and is_cdna4()),
    reason="AMD gfx950 is required for the head dim 512 Gluon extend tests",
)


def _problem(num_q_heads, num_kv_heads, query_lens, seq_lens, seed=0):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    pages = [math.ceil(length / PAGE) for length in seq_lens]
    shape = (sum(pages), PAGE, num_kv_heads, HEAD_DIM)
    k_cache = torch.randn(
        shape, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    v_cache = torch.randn(
        shape, device=DEVICE, dtype=torch.bfloat16, generator=generator
    )
    page_table = torch.zeros(
        len(seq_lens), max(pages), device=DEVICE, dtype=torch.int32
    )
    first = 0
    for request, count in enumerate(pages):
        page_table[request, :count] = torch.arange(
            first, first + count, device=DEVICE, dtype=torch.int32
        )
        first += count
    q = torch.randn(
        sum(query_lens),
        num_q_heads,
        HEAD_DIM,
        device=DEVICE,
        dtype=torch.bfloat16,
        generator=generator,
    )
    cu_q = torch.tensor(
        [0] + list(torch.tensor(query_lens).cumsum(0)), device=DEVICE, dtype=torch.int32
    )
    cu_kv = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0)), device=DEVICE, dtype=torch.int32
    )
    cache_seqlens = torch.tensor(seq_lens, device=DEVICE, dtype=torch.int32)
    return q, k_cache, v_cache, page_table, cu_q, cu_kv, cache_seqlens


def _run(problem, query_lens, seq_lens, **kwargs):
    from tokenspeed_kernel.ops.attention.mha import mha_extend_with_kvcache

    q, k_cache, v_cache, page_table, cu_q, cu_kv, cache_seqlens = problem
    return mha_extend_with_kvcache(
        q=q,
        cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_kv,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=max(query_lens),
        max_seqlen_k=max(seq_lens),
        is_causal=True,
        softmax_scale=HEAD_DIM**-0.5,
        solution="gluon",
        **kwargs,
    )


def _select(**overrides):
    import tokenspeed_kernel.ops.attention.mha  # noqa: F401  registers the kernels
    from tokenspeed_kernel.platform import current_platform
    from tokenspeed_kernel.registry import KernelRegistry
    from tokenspeed_kernel.selection import spec_matches_traits
    from tokenspeed_kernel.signature import dense_tensor_format, format_signature

    dtype = overrides.pop("dtype", torch.bfloat16)
    traits = {
        "head_dim": HEAD_DIM,
        "page_size": PAGE,
        "is_causal": True,
        "logit_cap": False,
        "return_lse": False,
        "sinks": False,
        "sliding_window": False,
    }
    traits.update(overrides)
    signature = format_signature(
        q=dense_tensor_format(dtype),
        k_cache=dense_tensor_format(dtype),
        v_cache=dense_tensor_format(dtype),
    )
    specs = KernelRegistry.get().get_for_operator(
        "attention",
        "mha_extend_with_kvcache",
        platform=current_platform(),
        format_signature=signature,
    )
    matching = [spec for spec in specs if spec_matches_traits(spec, traits)]
    matching.sort(key=lambda spec: -int(spec.priority))
    return matching[0].name if matching else None


def test_head_dim_512_selects_the_gluon_kernel():
    assert _select() == HD512_KERNEL
    assert _select(return_lse=True) == HD512_KERNEL
    # Head dims the original kernel serves keep it.
    assert _select(head_dim=128) == "gluon_mha_extend_gfx950"
    assert _select(head_dim=256) == "gluon_mha_extend_gfx950"


@pytest.mark.parametrize(
    "overrides",
    [
        {"sliding_window": True},
        {"sinks": True},
        {"is_causal": False},
        {"logit_cap": True},
        {"page_size": 128},
        {"dtype": torch.float8_e4m3fn},
    ],
    ids=["window", "sinks", "non-causal", "logit-cap", "page128", "fp8"],
)
def test_unvalidated_head_dim_512_variants_keep_the_triton_kernel(overrides):
    assert _select(**overrides) != HD512_KERNEL


# (query heads, KV heads, query rows, keys) of each request. Lengths cross page
# edges; rows of 1 are decode rows of a mixed batch; the small grids split the KV
# stream (split-K), the large one does not.
_CASES = [
    pytest.param(16, 2, [200, 1, 1, 70, 1], [500, 777, 129, 300, 64], id="mixed"),
    pytest.param(
        16, 2, [1] * 8, [3000, 12000, 65, 64, 1, 5000, 777, 4096], id="decode"
    ),
    pytest.param(16, 2, [4096], [4096 + 20000], id="one-chunk"),
    pytest.param(
        16, 2, [1000, 1, 1, 1, 333], [30000, 41000, 9000, 700, 5000], id="long-context"
    ),
    pytest.param(
        16, 2, [63, 64, 65, 129], [63, 64 + 64, 65 + 1, 129 + 4000], id="page-edges"
    ),
    pytest.param(8, 2, [300, 1, 17], [900, 2000, 1000], id="group4"),
    pytest.param(16, 2, [64] * 80, [64 + 640] * 80, id="no-split"),
]


@pytest.mark.parametrize("heads,kv_heads,query_lens,seq_lens", _CASES)
def test_matches_reference(heads, kv_heads, query_lens, seq_lens):
    from tokenspeed_kernel.numerics.torch.attention.mha import torch_paged_attention

    problem = _problem(heads, kv_heads, query_lens, seq_lens)
    q, k_cache, v_cache, page_table, *_ = problem
    expected, _ = torch_paged_attention(
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        query_lens,
        scale=HEAD_DIM**-0.5,
        window_left=None,
        sinks=None,
    )
    out = _run(problem, query_lens, seq_lens)
    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("heads,kv_heads,query_lens,seq_lens", _CASES[:2])
def test_lse_matches_reference(heads, kv_heads, query_lens, seq_lens):
    from tokenspeed_kernel.numerics.torch.attention.mha import torch_paged_attention

    problem = _problem(heads, kv_heads, query_lens, seq_lens, seed=1)
    q, k_cache, v_cache, page_table, *_ = problem
    _, expected_lse = torch_paged_attention(
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        query_lens,
        scale=HEAD_DIM**-0.5,
        window_left=None,
        sinks=None,
    )
    _, lse = _run(problem, query_lens, seq_lens, return_lse=True)
    torch.testing.assert_close(lse, expected_lse, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    "overrides",
    [{"window_left": 127}, {"is_causal": False}],
    ids=["window", "non-causal"],
)
def test_launcher_refuses_unvalidated_head_dim_512(overrides):
    from tokenspeed_kernel_amd.ops.gfx950.attention.mha.extend import (
        launch_gluon_mha_extend_gfx950,
    )

    query_lens, seq_lens = [4], [128]
    q, k_cache, v_cache, page_table, cu_q, cu_kv, cache_seqlens = _problem(
        16, 2, query_lens, seq_lens
    )
    kwargs = dict(is_causal=True, max_seqlen_q=4, max_seqlen_k=128)
    kwargs.update(overrides)
    with pytest.raises(ValueError, match="head dim 512"):
        launch_gluon_mha_extend_gfx950(
            q, cu_q, cu_kv, k_cache, v_cache, page_table, cache_seqlens, **kwargs
        )
