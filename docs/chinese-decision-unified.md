# Chinese Decision Unified (experimental)

Non-invasive model-family adapter for quincyqiang/chinese-decision-unified-4b
(and compatible 0.8B/2B letter-readout checkpoints). It shares Flide's Qwen3.5 dense
backbone across CUDA, ROCm and Apple MLX. Use the original safetensors directory
on every backend, without retraining, conversion or rewriting prompts.

Status: implementation for review; real-device/model parity and performance have not
been certified. Supports hmm-zh-v1 A–Z logits with optional span_head tensors.
Pointer, multimodal, adapter-only and bidirectional checkpoints are not supported.

## Install

Use Python 3.11 or 3.12. Install the upstream Flide-supported PyTorch build for
the target machine before installing the fork. Follow the upstream README for
CUDA/ROCm wheels and drivers; on Apple use native arm64 Python.

    python -m pip install -e .
    python -m pip install "chinese-decision @ git+https://github.com/yanqiangmiffy/chinese-decision.git@4708ede2c40e31fb8a851d58413c0e24e75f6326"
    python -m pip install pytest httpx
    hf download quincyqiang/chinese-decision-unified-4b --local-dir models/chinese-decision-unified-4b

The optional dependency is pinned to a source revision; the original processor
and SpanHead are imported, not copied. For offline deployments download wheels
and the HF snapshot beforehand, transfer them and install with --no-index
--find-links. Use distinct environments or images for different GPU ecosystems.

For CUDA/ROCm containers, choose the corresponding upstream Flide image and use
deploy/chinese-decision/Dockerfile. Supply the base image explicitly:

    docker build -f deploy/chinese-decision/Dockerfile --build-arg BASE_IMAGE=YOUR_UPSTREAM_FLIDE_IMAGE -t flide-unified .

For NVIDIA run with --gpus all; for AMD expose /dev/kfd and /dev/dri with the
required group permissions. Mount the local model directory read-only and
pass --host 0.0.0.0. On Apple use native macOS, not Docker.

## Run

All commands use the same checkpoint and config:

    flide-unified --config examples/chinese_decision/config.json --backend auto
    flide-unified --config examples/chinese_decision/config.json --backend cuda
    flide-unified --config examples/chinese_decision/config.json --backend rocm
    flide-unified --config examples/chinese_decision/config.json --backend mlx

Reference baseline, separately (may require significant memory):

    flide-unified --config examples/chinese_decision/config.json --backend reference --reference-device cpu --dtype float32 --port 8001

Reference on Apple PyTorch uses --reference-device mps; on CUDA/ROCm use
--reference-device cuda:0. Unavailable backends fail rather than silently falling back.
MLX supports Flide int8, not fp8. Start with BF16 for parity. Other quantization
settings are subject to upstream hardware/model support.
Set FLIDE_API_KEY in the environment for bearer authentication.

Decision-only clients can use the unchanged System One protocol:

    flide serve --model models/chinese-decision-unified-4b --format chinese_decision --device cuda:0

On MLX replace cuda:0 with mlx; on ROCm retain cuda:0 (PyTorch device namespace).

## Native API

GET /health: backend, device, name, extraction capability.
POST /v1/unified: native Chinese Decision Python Pipeline response.
For existing Chinese Decision HTTP clients, POST /v1/predict, /v1/decide and
/v1/extract return the original typed answer layout, using the source build_answer
function. GET /v1/info reports model configuration and admission limits.
These are compatibility routes, not the full original server: batch/tournament/compile,
training status, debug logits and server statistics are not implemented. Existing
Flide /v1/systemone remains available via flide serve.

    curl -s http://127.0.0.1:8000/v1/unified -H 'Content-Type: application/json' \
      -d '{"state":"左侧输卵管切除，创面无活动性出血。","questions":{"side":{"type":"noul","instructions":"是否明确记录左侧？"}},"types":{"解剖部位":"人体组织器官","手术操作":"手术操作"}}'

- questions/question: {"task":"decision","answers":{name:{candidate:probability}}}
- types: {"task":"extraction","entities":[{"text":...,"label":...,"start":...,"end":...,"score":...}]}
- both: {"task":"decision+extraction","answers":...,"entities":...}

Offsets are Python Unicode character offsets into the input (end exclusive).
Decision probability uses checkpoint temperature; entity decoding retains
none_shift, optional decision_shift, overlap resolution and source rounding.

## Architecture and limitations

- Original DecisionProcessor emits exact token IDs; Flide rooted() identifies common prefixes.
- Decisions read A–Z output-head rows without autoregressive generation.
- Extraction reads all final normalized hidden states via an on_device tensor head;
  original FP32 SpanHead scores bounded candidate chunks, with global decoding.
- CUDA/ROCm run SpanHead on GPU. MLX uses Flide's existing CPU tensor bridge and
  runs the same head on CPU. Native MLX SpanHead is a future optimization.
- Joint tasks submit separate plans because the decision and extraction prompts
  differ. CUDA/ROCm can pack them; MLX currently executes plans serially.
- Native API admits one in-flight request per process (429 when busy).
  Cross-request dynamic batching is not included. Multi-question prefix sharing
  still works within a request. Existing decision-only server is unchanged.
- Conservative configurable admission limits reject overlength input.

## Validation

    python -m pytest -q tests/test_chinese_decision_unified.py
    python examples/chinese_decision/check_tokens.py --model models/chinese-decision-unified-4b
    python examples/chinese_decision/bench.py \
      --reference http://127.0.0.1:8001 --candidate http://127.0.0.1:8000 \
      --requests examples/chinese_decision/requests.jsonl

The example cases are synthetic smoke tests, not clinical quality evidence.
Benchmark each backend on a held-out corpus. The harness reports serial E2E latency,
probability error, Top-1 agreement, and exact-span F1 against reference.
Thresholds are configurable screening criteria. Empty entity outputs are not
positive span-F1 evidence. Test long inputs, near-threshold cases, multilingual text,
single/multiple decisions and extraction separately, then joint tasks. Compare
BF16 before quantization. Real-device parity and performance are release gates.
