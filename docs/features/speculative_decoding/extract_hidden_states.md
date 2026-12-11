# Hidden State Extraction

The Hidden State Extraction feature allows vLLM to save intermediate layer activations from a target model during inference. This is useful for training [EAGLE](eagle.md)-style draft models, knowledge distillation, or offline analysis of model internals.

!!! note
    It is possible to save the last-layer's output hidden states by passing `num_hidden_layers` as a layer id. Note that these are _not_ normalized using the output norm.

## Offline Example

```python
import tempfile

from vllm import LLM, SamplingParams
from vllm.config.kv_transfer import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import (
    example_hidden_states_connector,
)

with tempfile.TemporaryDirectory() as tmpdir:
    llm = LLM(
        model="Qwen/Qwen3-8B",
        speculative_config={
            "method": "extract_hidden_states",
            "num_speculative_tokens": 1,
            "draft_model_config": {
                "hf_config": {
                    "eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4],
                },
            },
        },
        kv_transfer_config=KVTransferConfig(
            kv_connector="ExampleHiddenStatesConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "shared_storage_path": tmpdir,
            },
        ),
    )

    outputs = llm.generate(
        ["The future of AI is"],
        SamplingParams(max_tokens=1),
    )

    for output in outputs:
        path = output.kv_transfer_params["hidden_states_path"]
        obj = example_hidden_states_connector.load_hidden_states(path)
        print(f"token_ids: {obj['token_ids'].shape}")
        print(f"hidden_states: {obj['hidden_states'].shape}")
```

A complete example is available at [`examples/features/speculative_decoding/extract_hidden_states_offline.py`](../../../examples/features/speculative_decoding/extract_hidden_states_offline.py).

## Online Example

For improved performance, it is recommended to use a RAM-mounted file system such as `/dev/shm/` for online usage in which the client cleans up the files soon after they are generated.

```bash
vllm serve Qwen/Qwen3-8B \
    --speculative-config '{"method": "extract_hidden_states", "num_speculative_tokens": 1, "draft_model_config": {"hf_config": {"eagle_aux_hidden_state_layer_ids": [1, 2, 3, 4]}}}' \
    --kv-transfer-config '{"kv_connector": "ExampleHiddenStatesConnector", "kv_role": "kv_producer", "kv_connector_extra_config": {"shared_storage_path": "/dev/shm/hidden_states"}}'
```

## Per-Request Options

Both offline and online modes support per-request options via `kv_transfer_params`:

| Parameter | Default | Description |
| --- | --- | --- |
| `hidden_states_path` | Auto-generated | Custom file path for saving hidden states. If not set, files are saved to `<shared_storage_path>/<request_id>.safetensors`. Requires `allow_custom_save_path` to be enabled in the server config. |
| `include_output_tokens` | `False` | When `True`, save hidden states for both prompt and generated output tokens. When `False`, only prompt token hidden states are saved. |

### Offline usage

Pass per-request options via `extra_args` on `SamplingParams`:

```python
SamplingParams(
    max_tokens=32,
    extra_args={
        "kv_transfer_params": {
            "hidden_states_path": "/tmp/my_output.safetensors",
            "include_output_tokens": True,
        }
    },
)
```

### Online usage

Pass `kv_transfer_params` as a top-level field in the API request:

```json
{
    "model": "Qwen/Qwen3-8B",
    "messages": [{"role": "user", "content": "Hello"}],
    "max_tokens": 32,
    "kv_transfer_params": {
        "hidden_states_path": "/tmp/my_output.safetensors",
        "include_output_tokens": true
    }
}
```

## Configuration

The `kv_connector_extra_config` dict accepts these server-level options:

| Parameter | Default | Description |
| --- | --- | --- |
| `shared_storage_path` | `/tmp` | Directory where hidden state files are saved (used when `hidden_states_path` is not set per-request) |
| `allow_custom_save_path` | `False` | Allow API clients to specify custom file paths via `hidden_states_path`. When disabled, client-provided paths are ignored with a warning. Enable only with trusted clients — custom paths can write to arbitrary locations on the server. |
| `num_writer_threads` | `8` | Thread pool size for async disk writes |
| `use_synchronization_lock` | `True` | Use file locks so concurrent readers block until writes complete. Can be disabled for batch generation where synchronization is not needed. |

## Output Format

Each request produces a `.safetensors` file containing:

- **`hidden_states`** — shape `[num_tokens, num_extracted_layers, hidden_size]`
- **`token_ids`** — shape `[num_tokens]`

The file path is returned in `output.kv_transfer_params["hidden_states_path"]`. Use `load_hidden_states()` from the connector module to read the file with proper synchronization.

## Specific Models

### Nemotron 3.5 Parse

To extract hidden states from `nvidia/Nemotron-3.5-Parse`, serve it with `--trust-remote-code` and the flags in the [online example](#online-example). Send the page image and Parse task prompt together as shown in [NVIDIA's serving example](https://huggingface.co/nvidia/Nemotron-3.5-Parse/blob/main/docs/serving.md). The exported states include the model's image prefix tokens.

## Bounded capture during generation

This fork can record every executed input token's post-block residual stream
before final normalization. Configure it once at engine startup. All requests
on that engine participate. Use a CUDA text-generation model exposing all layer
outputs through vLLM's auxiliary hidden-state interface, such as native Llama
or Qwen3. The capture worker takes layers 1 through the model depth in order.

```bash
vllm serve Qwen/Qwen3-0.6B --dtype bfloat16 --no-enable-prefix-caching \
    --aux-output-config '{"activation_capture_dir":"./recordings","activation_buffer_bytes":67108864}'
```

The producer packs token IDs and residuals on the compute stream, before the
next forward can overwrite graph outputs. A dedicated CUDA stream copies the
packed bytes to pinned host memory. One writer waits on CUDA events and
appends batches sequentially. Two reusable slots share the configured host
payload budget. The device staging allocation is the same size. Model outputs,
allocator rounding, request metadata and filesystem caches are additional.
The budget must fit two rows. A row consumes
`4 + layers * hidden_size * dtype_bytes` bytes.

When both slots are busy the producer waits for a write. Use sustained disk
bandwidth divided by row size as a first estimate of admissible processed
tokens per second. Include prompt tokens in that rate. Admission and traffic
shaping are external to this connector. Provision headroom for prefill bursts.

### Coverage and lifecycle

- Chunked prefills and decode batches retain engine request IDs and logical
  positions. Preemption may produce multiple executions at one position.
  An abort preserves rows already executed. A token sampled at the end of
  generation has a residual only if it subsequently enters a forward pass.
- Prefix hits can bypass execution. This mode requires prefix caching, KV
  transfer, speculative decoding and fast KV-sharing prefill to be disabled.
  Capture supports a single CUDA GPU and token-ID inputs.
- Request completion can precede persistence. A failed write raises on slot
  reuse or drain. Graceful worker shutdown drains writes, checks the row
  counts, syncs payload and index, and publishes `complete.json`. An
  interrupted archive can contain a readable prefix. Treat archives without
  the completion marker as incomplete.
- Each worker creates a private run directory under the configured root.
  Both token IDs and activation data are plaintext. Use a volume authorized
  for the traffic, with appropriate encryption and retention.

### Read and audit a recording

`index.jsonl` begins with the model, requested revision, layer order, residual
dtype, byte order and row size. Each following record references one contiguous
chunk in `rows.bin` with its offset, CRC32 and ordered
`[engine_request_id, first_position, count]` spans. The chunk starts with
`rows` native int32 token IDs followed by native residual values in contiguous
`[rows, layers, hidden_size]` order.

```bash
python vllm/distributed/aux_output_connector/activation_archive.py recordings/activations-RUN
```

The verifier checks chunk order, checksums, span lengths and total bytes against
the completion marker. The summary includes scheduled and written forward rows,
elapsed wall time, payload bytes, staging capacity and cumulative time spent
reclaiming slots. For independent coverage validation, compare request positions
and token IDs to the workload. To access tensors on a machine with matching
byte order, use the streaming reader.

```python
from pathlib import Path

import torch

from vllm.distributed.aux_output_connector.activation_archive import read_activation_chunks

for schema, chunk, payload in read_activation_chunks(Path("recordings/activations-RUN")):
    rows = chunk["rows"]
    raw = bytearray(payload)
    ids = torch.frombuffer(raw, dtype=torch.int32, count=rows)
    dtype = getattr(torch, schema["dtype"].removeprefix("torch."))
    states = torch.frombuffer(raw, dtype=dtype, offset=4 * rows).reshape(
        rows, len(schema["layers"]), schema["hidden_size"]
    )
```

### Measure latency and throughput

Use the same GPU, model revision, dtype, concurrency, token lengths, serving
options and disk for three runs. Start each server separately and warm it with
the same workload. Set a small model length and batch limit that fit all three
modes on the test GPU. For example, in Bash:

```bash
model=Qwen/Qwen3-0.6B
common=("$model" --dtype bfloat16 --no-enable-prefix-caching --max-model-len 512 --max-num-batched-tokens 512)

# Vanilla
vllm serve "${common[@]}"

# Existing request-completion connector, all layers
spec=$(python -c 'import json; from transformers import AutoConfig; depth=AutoConfig.from_pretrained("Qwen/Qwen3-0.6B").num_hidden_layers; print(json.dumps(dict(method="extract_hidden_states", num_speculative_tokens=1, draft_model_config=dict(hf_config=dict(eagle_aux_hidden_state_layer_ids=list(range(1,depth+1)))))))')
vllm serve "${common[@]}" --speculative-config "$spec" \
    --kv-transfer-config '{"kv_connector":"ExampleHiddenStatesConnector","kv_role":"kv_producer","kv_connector_extra_config":{"shared_storage_path":"./existing"}}'

# Bounded streaming connector
vllm serve "${common[@]}" \
    --aux-output-config '{"activation_capture_dir":"./recordings","activation_buffer_bytes":67108864}'
```

In a client shell, run the following against each server. Change the result
filename per run. The extra request parameter enables decode capture for the
existing connector. Reserve storage for all runs, including warmup.

```bash
vllm bench serve --model Qwen/Qwen3-0.6B --dataset-name random \
    --random-input-len 128 --random-output-len 64 --ignore-eos \
    --seed 7 --num-prompts 128 --max-concurrency 16 \
    --extra-body '{"kv_transfer_params":{"include_output_tokens":true}}' \
    --percentile-metrics itl,ttft --metric-percentiles 99 \
    --save-result --result-filename bounded.json
```

Repeat at the intended arrival rate and at saturation. Compare p99 ITL and
total-token throughput to vanilla. Report disk type, bytes per second and
drain time separately from client latency. The initial targets are complete,
bit-exact capture, less than 5% p99 ITL increase and less than 5% throughput
loss. Run the bounded capture integration test with a tiny pool to exercise
slot reuse and compare per-layer values and token histories.
