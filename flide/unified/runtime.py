"""One native request contract, explicit device selection and reference runtime."""
from __future__ import annotations
import platform
import sys
from dataclasses import dataclass
from .contract import Limits, normalize_request, task_result


@dataclass(frozen=True)
class Target:
    backend: str
    device: str


def resolve_target(backend="auto", device_id=0, reference_device="cpu"):
    """ROCm uses PyTorch's cuda:N namespace. No silent fallback."""
    import torch
    if device_id < 0:
        raise ValueError("device_id must be nonnegative")
    is_apple = sys.platform == "darwin" and platform.machine() == "arm64"
    if backend == "reference":
        dev = torch.device(reference_device)
        if dev.type == "cuda" and (not torch.cuda.is_available() or
                                   (dev.index is not None and dev.index >= torch.cuda.device_count())):
            raise RuntimeError("reference CUDA/ROCm device is unavailable")
        if dev.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("reference MPS device is unavailable")
        if dev.type not in ("cpu", "cuda", "mps"):
            raise ValueError("reference_device must be cpu, cuda:N or mps")
        return Target("reference", str(dev))
    if backend == "auto":
        if is_apple:
            backend = "mlx"
        elif torch.cuda.is_available():
            backend = "rocm" if torch.version.hip else "cuda"
        else:
            raise RuntimeError("No Flide accelerator detected; select --backend reference explicitly")
    if backend == "mlx":
        if not is_apple or device_id != 0:
            raise RuntimeError("mlx needs Apple Silicon macOS and device_id=0")
        import mlx.core as mx
        if not mx.metal.is_available():
            raise RuntimeError("MLX Metal is unavailable")
        return Target("mlx", "mlx")
    if backend not in ("cuda", "rocm"):
        raise ValueError(f"unknown backend {backend!r}")
    if not torch.cuda.is_available() or device_id >= torch.cuda.device_count():
        raise RuntimeError("requested GPU is unavailable")
    actual = "rocm" if torch.version.hip else "cuda"
    if actual != backend:
        raise RuntimeError(f"requested {backend}, but installed PyTorch is {actual}")
    return Target(backend, f"cuda:{device_id}")


class UnifiedRuntime:
    """Native CJ decision, extraction and joint tasks on one loaded Flide engine."""

    def __init__(self, model, target, *, limits=None, dtype=None, quantize=None, budget=None):
        from flide import Engine
        from .format import ChineseDecisionFormat  # noqa: F401
        from flide.runtime.env import check_device, default_dtype
        if target.backend == "reference":
            raise ValueError("use ReferenceRuntime for reference")
        if target.backend == "mlx" and quantize == "fp8":
            raise ValueError("MLX supports int8, not fp8")
        check_device(target.device)
        self.target, self.limits = target, limits or Limits()
        self.engine = Engine(model=model, format="chinese_decision", device=target.device,
            dtype=dtype or default_dtype(target.device, quantize), budget=budget,
            backbone_options={"quantize": quantize} if quantize else {},
            limits=self.limits)
        self.family = self.engine.format
        self.config = self.family.config
        self.can_extract = self.family.config.can_extract and self.family.span_head is not None

    def predict(self, request):
        import torch
        data = normalize_request(request, self.limits)
        plans = []
        decision, extraction = "questions" in data, "types" in data
        if decision:
            plans.append(self.family.decision_plan(data["state"], data["questions"]))
        if extraction:
            plans.append(self.family.extraction_plan(data["text"], data["types"]))
        token_count = sum(p.tokens for p in plans if p is not None)
        if token_count > self.limits.max_request_tokens:
            raise ValueError(f"request has {token_count} planned tokens; limit is {self.limits.max_request_tokens}")
        # Different trained prompts: separate plans submitted together, not invented shared input.
        with torch.inference_mode():
            outputs = self.engine.run_plans(plans)[0] if token_count else [None] * len(plans)
            answers, found = None, None
            if decision:
                answers = self.family.decision_answers(plans[0], outputs[0])
            if extraction:
                plan = plans[-1]
                found = [] if plan is None else self.family.extraction_answers(
                    plan, outputs[-1], data["threshold"])
            return task_result(answers, found)


class ReferenceRuntime:
    """Original pipeline, explicit CPU/CUDA/ROCm/MPS correctness baseline."""

    def __init__(self, model, target, *, limits=None, dtype=None):
        import torch
        from decision.pipeline import DecisionPipeline
        self.target, self.limits = target, limits or Limits()
        self.pipe = DecisionPipeline.from_pretrained(model, device=target.device,
            dtype=getattr(torch, dtype) if dtype else None)
        self.config = self.pipe.model.config
        self.can_extract = self.pipe.can_extract
        self.pipe.processor.max_extraction_length = self.limits.max_extraction_length

    def predict(self, request):
        import torch
        data = normalize_request(request, self.limits)
        proc = self.pipe.processor
        count = 0
        if "questions" in data:
            count += sum(len(proc.encode_question(data["state"], q)["input_ids"])
                         for q in data["questions"].values())
        if "types" in data:
            if not self.can_extract:
                raise ValueError("checkpoint has no span head")
            item = proc.encode_extraction(proc.extraction_row(data["text"], data["types"]))
            if item is None or len(item["cands"]) > self.limits.max_span_candidates:
                raise ValueError("extraction exceeds admission limits")
            count += len(item["input_ids"])
        # Reference computes full prompts independently; its cost can exceed the forked budget.
        if count > self.limits.max_request_tokens:
            raise ValueError("reference request exceeds token budget")
        with torch.inference_mode():
            return self.pipe(data)


def build_runtime(model, backend="auto", device_id=0, reference_device="cpu", *,
                  limits=None, dtype=None, quantize=None, budget=None):
    target = resolve_target(backend, device_id, reference_device)
    if target.backend == "reference":
        if quantize:
            raise ValueError("reference runtime does not implement engine quantization")
        return ReferenceRuntime(model, target, limits=limits, dtype=dtype)
    return UnifiedRuntime(model, target, limits=limits, dtype=dtype, quantize=quantize, budget=budget)


# SPDX-License-Identifier: Apache-2.0
