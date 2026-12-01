"""Flide format for Chinese Decision's hmm-zh-v1 letter and span readouts."""
from __future__ import annotations
import copy
import math
from dataclasses import replace
from pathlib import Path
from flide.formats import Format, Plan, Read, register
from flide.formats.base import rooted
from .contract import Limits, normalize_request


def _dependency():
    try:
        from decision.configuration import DecisionConfig, PROMPT_VERSION
        from decision.processing import DecisionProcessor
    except ImportError as exc:
        raise RuntimeError("Install the pinned Chinese Decision dependency; see docs/chinese-decision-unified.md") from exc
    return DecisionConfig, PROMPT_VERSION, DecisionProcessor


class KeepHidden:
    """Keep dense rows as tensors; avoid materializing Python float lists."""
    on_device = True

    def __call__(self, hidden):
        return hidden.detach().clone()


@register("chinese_decision")
class ChineseDecisionFormat(Format):
    backbones = ("qwen3_5", "qwen3_5_text")
    max_choice_options = max_score_levels = 26
    attention = "causal"

    @classmethod
    def detect(cls, model_dir, config, decision_config):
        dc = decision_config or {}
        return (getattr(config, "model_type", None) in cls.backbones
                and dc.get("prompt_version") == "hmm-zh-v1" and not dc.get("pointer"))

    def __init__(self, model_dir, tokenizer=None, limits=None):
        DecisionConfig, prompt_version, Processor = _dependency()
        self.model_dir = str(model_dir)
        self.limits = limits or Limits()
        if not (Path(self.model_dir) / "decision_config.json").is_file():
            raise ValueError("Chinese Decision requires the original decision_config.json")
        self.config = DecisionConfig.from_pretrained(self.model_dir)
        if self.config.prompt_version != prompt_version or self.config.pointer is not None:
            raise ValueError("only hmm-zh-v1 letter readout is supported; pointer checkpoints are not supported")
        if not math.isfinite(self.config.temperature) or self.config.temperature <= 0:
            raise ValueError("checkpoint temperature must be finite and positive")
        if tokenizer is None:
            self.processor = Processor.from_pretrained(self.model_dir,
                max_extraction_length=self.limits.max_extraction_length)
        else:
            self.processor = Processor(tokenizer, self.config,
                max_extraction_length=self.limits.max_extraction_length)
        self.tokenizer = self.processor.tokenizer
        self.letter_ids = self.processor.letter_ids
        self.max_choice_options = self.max_score_levels = min(26, self.config.max_options)
        self.span_head = None

    def for_thread(self):
        # Processor owns the tokenizer and unit-token cache; rebuild both per thread.
        _, _, Processor = _dependency()
        twin = copy.copy(self)
        twin.tokenizer = copy.deepcopy(self.tokenizer)
        twin.processor = Processor(twin.tokenizer, self.config,
            max_extraction_length=self.limits.max_extraction_length)
        return twin

    def load_heads(self, backbone):
        from flide.formats.next_token import TokenRows
        weight, bias = backbone.output_head()
        heads = {"letters": TokenRows(weight, self.letter_ids, bias,
                     softcap=getattr(backbone, "logit_softcap", None)),
                 "span_hidden": KeepHidden()}
        if self.config.can_extract:
            from decision.modeling import read_span_head
            self.span_head = read_span_head(self.model_dir, self.config.extraction, backbone.device).float().eval()
        return heads

    def decision_plan(self, state, questions):
        items = [self.processor.encode_question(state, q) for q in questions.values()]
        for item in items:
            if not 2 <= len(item["options"]) <= self.max_choice_options:
                raise ValueError("candidate count exceeds checkpoint limits")
        # Original processor emits exact token IDs; share only the actual common prefix.
        plan = Plan([], [list(item["input_ids"]) for item in items], (Read("letters"),),
                    data=list(zip(questions.keys(), items)))
        return rooted(plan)

    def decision_answers(self, plan, outputs):
        from decision.serving.backends import candidate_probabilities
        answers = {}
        for (name, item), out in zip(plan.data, outputs, strict=True):
            keys = [key for key, _ in item["options"]]
            probs = candidate_probabilities(out[0][0][:len(keys)], self.config.temperature)
            answers[name] = dict(zip(keys, probs, strict=True))
        return answers

    def extraction_plan(self, text, types):
        if not self.config.can_extract or self.span_head is None:
            raise ValueError("this checkpoint does not have a loaded span head")
        item = self.processor.encode_extraction(self.processor.extraction_row(text, types))
        if item is None:
            raise ValueError("extraction prompt exceeds max_extraction_length")
        if len(item["cands"]) > self.limits.max_span_candidates:
            raise ValueError("too many candidate spans; reduce the text or split explicitly")
        if not item["cands"]:
            return None
        ids = list(item["input_ids"])
        # SpanHead pools across arbitrary token ranges, so every final hidden row is needed.
        return Plan([], [ids], (Read("span_hidden", positions=tuple(range(-len(ids), 0))),), data=item)

    def extraction_answers(self, plan, outputs, threshold):
        import torch
        from decision.pipeline import entities
        item, hidden = plan.data, outputs[0][0]
        if not isinstance(hidden, torch.Tensor):
            raise RuntimeError("span_hidden head did not return a tensor")
        if hidden.ndim != 2 or hidden.shape[0] != len(item["input_ids"]):
            raise RuntimeError("unexpected dense hidden-state shape")
        device = next(self.span_head.parameters()).device
        hidden = hidden.to(device=device, dtype=torch.float32).unsqueeze(0)
        batch = self.processor.collate_extraction([item]).to(device)
        # Bound the N x (4*hidden_size+width) intermediate; decode globally after scoring.
        fields = ("span_row", "span_first", "span_last", "span_next", "span_width", "targets", "mask")
        parts = []
        with torch.inference_mode():
            for start in range(0, len(item["cands"]), self.limits.span_chunk):
                end = start + self.limits.span_chunk
                piece = replace(batch, **{name: getattr(batch, name)[start:end] for name in fields})
                utilities = self.span_head(hidden, piece).float()
                if not torch.isfinite(utilities).all().item():
                    raise RuntimeError("non-finite span utilities")
                parts.append(utilities.cpu())
        extraction = self.config.extraction
        found = self.processor.decode_spans(item, torch.cat(parts, dim=0),
            none_shift=extraction.none_shift, threshold=threshold,
            decision_shift=extraction.decision_shift)
        return entities(item["text"], found)

    def plan(self, request, **options):
        """Existing Flide System One endpoint: decisions only."""
        if any(getattr(request, k, None) is not None for k in ("types", "images", "media", "video", "videos")):
            raise ValueError("use flide-unified /v1/unified for extraction; media is not supported")
        data = normalize_request({"state": request.state, "questions": {
            k: q.model_dump(exclude_unset=True) for k, q in request.questions.items()}}, self.limits)
        plan = self.decision_plan(data["state"], data["questions"])
        if plan.tokens > self.limits.max_request_tokens:
            raise ValueError("decision request exceeds token budget")
        return plan

    def finish(self, request, plan, outputs, **options):
        from flide.formats.answers import make_choice, make_noul, make_score
        from flide.formats.schema import SystemOneResponse, Usage
        native = self.decision_answers(plan, outputs)
        answers = {}
        for name, probs in native.items():
            q = request.questions[name]
            if q.type == "noul":
                answers[name] = make_noul(probs["true"])
            elif q.type == "choice":
                answers[name] = make_choice(list(probs), list(probs.values()))
            else:
                answers[name] = make_score(list(q.criteria), list(probs.values()))
        return SystemOneResponse(model=request.model, answers=answers,
            usage=Usage(input_tokens=plan.tokens, output_tokens=len(answers))), {"format": self.name}


# SPDX-License-Identifier: Apache-2.0
