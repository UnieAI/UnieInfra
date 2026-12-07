# Server parameters

Use this categorized index to find the server configuration reference for your
task. Each topic has a focused page with the complete parameters, constraints,
and operational details. The original section anchors remain available here.
TokenSpeed uses familiar serving parameter names where the semantics match and
keeps TokenSpeed-specific knobs for runtime features with different meaning.

For a compact compatibility table, see
[Compatible parameters](./compatible-parameters.md).

## Model loading

- [Model loading](model-loading.md)
- <a id="checkpoint-prefetch-and-tp-shards"></a>[Checkpoint prefetch and TP shards](model-loading.md#checkpoint-prefetch-and-tp-shards)

## Plugin server arguments

- [Plugin server arguments](plugins.md)

## Sparse KV offloading

- [Sparse KV offloading](kv-offloading.md)

## Precision and quantization

- [Precision and quantization](precision.md)
- <a id="qwen-fp8-attention-projections"></a>[Qwen FP8 attention projections](precision.md#qwen-fp8-attention-projections)
- <a id="projection-fusion"></a>[Projection fusion](precision.md#projection-fusion)

## Numerics

- [Numerics](numerics.md)

## API surface

- [API surface](api.md)
- <a id="weight-versions"></a>[Weight versions](weight-updates.md#weight-versions)
- <a id="npu-top-p-sampling"></a>[NPU top-p sampling](api.md#npu-top-p-sampling)
- <a id="logprobs"></a>[Logprobs](api.md#logprobs)
- <a id="rl-weight-updates"></a>[RL weight updates](weight-updates.md#rl-weight-updates)
- <a id="releasing-gpu-memory---enable-memory-saver"></a><a id="releasing-gpu-memory-enable-memory-saver"></a>[Release GPU memory](weight-updates.md#releasing-gpu-memory---enable-memory-saver)
- <a id="weight-updates-under-attention-dp"></a>[Weight updates under attention DP](weight-updates.md#weight-updates-under-attention-dp)
- <a id="mooncake-weight-updates"></a>[Mooncake weight updates](weight-updates.md#mooncake-weight-updates)

## Scheduler and memory

- [Scheduler and memory](scheduler-memory.md)

The longest prompt the engine accepts (`max_input` in the startup line
`Single-request token limit`, also `max_req_input_len` in the gateway's worker
info) is `min(--max-model-len, what the KV pool holds for one request) - 1`.
For a model with sliding-window layers the pool term depends on the chunk
size: every sliding group keeps one whole prefill chunk resident beside its
window, so the default 8192-token chunk takes about a third of a small pool
away from the full-attention group
([scheduler design 1.4](../design/scheduler.md)). gemma-4-31B-it at TP1 on a
96 GB GPU at `--gpu-memory-utilization 0.90` holds 199,614 tokens with the
default chunk and cannot serve 256K prompts. Either `--kv-cache-dtype fp8`
(twice the parents; the cache holds 496,831 tokens for one request) or
`--chunked-prefill-size 1024` (276,927) reaches `--max-model-len 262144`; `2048` falls 1.2K tokens
short. Read the startup line to check a configuration. A prompt above the
limit is rejected per request with a `ValueError` in the input processor.

## Parallelism

- [Parallelism](parallelism.md)
- <a id="expert-placement"></a>[Expert placement](parallelism.md#expert-placement)

## Backend selection

- [Backend selection](backends.md)

## Reasoning and tool calling

- [Reasoning and tool calling](reasoning-tools.md)
- <a id="thinking-budget"></a>[Thinking budget](reasoning-tools.md#thinking-budget)

Gemma 4 checkpoints (`gemma-4` ids, `gemma4` model type, or
`Gemma4ForConditionalGeneration` / `Gemma4ForCausalLM`) get
`--reasoning-parser gemma4` (engine and gateway) and `--tool-call-parser gemma4`
unless one is named. Their template's `tool_calls` field is rejected by the
gateway's template parsers (every chat request answers HTTP 400
`invalid_parser_configuration`), so the template default does not apply to
them. With `chat_template_kwargs: {"enable_thinking": true}` the model writes
its thinking between `<|channel>thought` and `<channel|>`; the `gemma4`
reasoning parser moves it to `reasoning_content`, and without it the thinking
stays in `content`.

Gemma 4's tokenizer adds no BOS to raw `/v1/completions` prompts (the same as
the Hugging Face tokenizer); start such prompts with `<bos>`. Chat requests get
exactly one BOS from the chat template.

## Speculative decoding

- [Speculative decoding](speculative-decoding.md)
- <a id="draft-graph-overlap"></a>[Draft graph overlap](speculative-decoding.md#draft-graph-overlap)
- <a id="synthetic-acceptance-length"></a>[Synthetic acceptance length](speculative-decoding.md#synthetic-acceptance-length)
- <a id="eagle-4"></a>[EAGLE-4](speculative-decoding.md#eagle-4)
- <a id="draft-prob-rejection-sampling"></a>[Draft-prob rejection sampling](speculative-decoding.md#draft-prob-rejection-sampling)
- <a id="dflash-with-a-base-draft"></a>[DFLASH with a base draft](speculative-decoding.md#dflash-with-a-base-draft)
- <a id="dflash-with-a-dflash2-draft"></a>[DFLASH with a DFlash2 draft](speculative-decoding.md#dflash-with-a-dflash2-draft)

## PD transport

- [PD transport](pd-transport.md)
- <a id="decode-receive-capacity"></a>[Decode receive capacity](pd-transport.md#decode-receive-capacity)
- <a id="pd-admission"></a><a id="p-d-admission"></a>[P/D admission](pd-transport.md#pd-admission)
- <a id="failed-decode-receive-retirement"></a>[Failed decode receive retirement](pd-transport.md#failed-decode-receive-retirement)

## Observability

- [Observability](observability.md)
- <a id="prometheus-metrics"></a>[Prometheus metrics](observability.md#prometheus-metrics)
- <a id="request-metrics"></a>[Request metrics](observability.md#request-metrics)
- <a id="otlp-tracing"></a>[OTLP tracing](observability.md#otlp-tracing)
- <a id="request-lifecycle-logs"></a>[Request lifecycle logs](observability.md#request-lifecycle-logs)
- <a id="pd-phase-metrics"></a>[PD phase metrics](observability.md#pd-phase-metrics)
- <a id="per-request-stats"></a>[Per-request stats](observability.md#per-request-stats)
- <a id="kv-cache-events"></a>[KV cache events](observability.md#kv-cache-events)
- <a id="pd-kv-transfer-metrics"></a>[PD KV transfer metrics](observability.md#pd-kv-transfer-metrics)

## TokenSpeed-specific runtime knobs

- [Runtime knobs](runtime.md)
- <a id="retraction-snapshot-pool"></a>[Retraction snapshot pool](runtime.md#retraction-snapshot-pool)
- <a id="host-l2-and-mooncake-store-l3"></a>[Host L2 and Mooncake Store L3](cache-tiers.md#host-l2-and-mooncake-store-l3)
- <a id="shared-l2-pool"></a>[Shared L2 pool](cache-tiers.md#shared-l2-pool)
- <a id="peer-prefix-sharing"></a>[Peer prefix sharing](cache-tiers.md#peer-prefix-sharing)
- <a id="local-disk-tier"></a>[Local Disk tier](cache-tiers.md#local-disk-tier)
- <a id="block-verification-experimental"></a>[Block verification (experimental)](speculative-decoding.md#block-verification-experimental)
