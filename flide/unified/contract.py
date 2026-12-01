"""Backend-independent native Chinese Decision request contract."""
from __future__ import annotations
import json
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Limits:
    max_questions: int = 64
    max_types: int = 64
    max_input_chars: int = 65536
    max_request_tokens: int = 65536
    max_span_candidates: int = 80000
    max_extraction_length: int = 4096
    span_chunk: int = 512

    def __post_init__(self):
        for name, value in vars(self).items():
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")


def normalize_request(request, limits):
    """Preserve insertion order and source options; never silently truncate."""
    if not isinstance(request, dict):
        raise ValueError("request must be an object")
    unknown = set(request) - {"state", "text", "questions", "question", "types", "threshold", "model"}
    if unknown:
        raise ValueError(f"unsupported request fields: {', '.join(sorted(unknown))}")
    if len(json.dumps(request, ensure_ascii=False)) > limits.max_input_chars:
        raise ValueError("request exceeds max_input_chars")
    if "question" in request and "questions" in request:
        raise ValueError("send question or questions, not both")
    decision = "question" in request or "questions" in request
    extraction = "types" in request
    if not decision and not extraction:
        raise ValueError("request requires questions/question, types, or both")
    result = {}
    if decision:
        questions = request.get("questions", {"q": request.get("question")})
        if not isinstance(questions, dict) or not 1 <= len(questions) <= limits.max_questions:
            raise ValueError(f"questions must contain 1..{limits.max_questions} items")
        for name, q in questions.items():
            if not isinstance(name, str) or not name or not isinstance(q, dict):
                raise ValueError("questions must map nonempty names to question objects")
            if q.get("instructions") is None:
                raise ValueError(f"{name}: instructions is required")
            if set(q) - {"type", "instructions", "criteria"}:
                raise ValueError(f"{name}: unsupported question fields")
            kind, criteria = q.get("type"), q.get("criteria")
            if kind == "choice":
                valid = isinstance(criteria, dict) and 2 <= len(criteria) <= 26
            elif kind == "score":
                valid = isinstance(criteria, list) and 2 <= len(criteria) <= 26
            elif kind == "noul":
                valid = criteria is None or (isinstance(criteria, dict) and not set(criteria) - {"false", "true"})
            else:
                valid = False
            if not valid:
                raise ValueError(f"{name}: invalid type/criteria; letter readout requires 2..26 candidates")
        result.update(state=request.get("state", request.get("text")), questions=questions)
    if extraction:
        text, types = request.get("text", request.get("state")), request["types"]
        if not isinstance(text, str):
            raise ValueError("extraction requires string text (or string state)")
        if not isinstance(types, (list, dict)) or not 1 <= len(types) <= limits.max_types:
            raise ValueError(f"types must contain 1..{limits.max_types} entries")
        if any(not isinstance(k, str) or not k.strip() for k in types) or len(set(types)) != len(types):
            raise ValueError("entity types must have unique, nonempty string names")
        if isinstance(types, dict) and any(not isinstance(v, str) for v in types.values()):
            raise ValueError("type descriptions must be strings")
        threshold = request.get("threshold", 0.0)
        if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
                or not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("threshold must be a number between 0 and 1")
        result.update(text=text, types=types, threshold=float(threshold))
    elif "threshold" in request:
        raise ValueError("threshold is only supported for extraction")
    return result


def task_result(answers, entities):
    if answers is not None and entities is not None:
        return {"task": "decision+extraction", "answers": answers, "entities": entities}
    if answers is not None:
        return {"task": "decision", "answers": answers}
    return {"task": "extraction", "entities": entities}


# SPDX-License-Identifier: Apache-2.0
