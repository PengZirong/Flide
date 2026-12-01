"""Native API and original Chinese Decision typed HTTP compatibility routes."""
from __future__ import annotations
import hmac
import threading
import time
from typing import Any
from fastapi import FastAPI, Header, HTTPException
from .contract import normalize_request


def typed_response(result, request, runtime, name, start):
    """Use the source service's own response conversion, not a new confidence formula."""
    from decision.processing import options_for
    from decision.serving.api import build_answer
    data = normalize_request(request, runtime.limits)
    out = {"task": result["task"], "model": name}
    if "answers" in result:
        answers = {}
        for key, q in data["questions"].items():
            options = options_for(q, runtime.config.max_options)
            answers[key] = build_answer(q["type"], options,
                [result["answers"][key][candidate] for candidate, _ in options])
        out["answers"] = answers
    if "entities" in result:
        out.update(text=data["text"], entities=result["entities"])
    out["latency_ms"] = round(1000 * (time.perf_counter() - start), 3)
    return out


def create_app(runtime, name, api_key=None):
    app = FastAPI(title="Flide Chinese Decision Unified", version="0.1.0")
    # Stateful engine and tokenizer: one in-flight call per engine.
    slot = threading.BoundedSemaphore(1)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": name, "backend": runtime.target.backend,
                "device": runtime.target.device, "extraction": runtime.can_extract,
                "can_extract": runtime.can_extract,
                "temperature": getattr(getattr(runtime, "config", None), "temperature", None)}

    @app.get("/v1/info")
    def info():
        config = runtime.config
        return {**health(), "version": app.version, "prompt_version": config.prompt_version,
                "readout": "letters", "max_length": config.max_length,
                "limits": {**vars(runtime.limits), "max_candidates": config.max_options}}

    def execute(request, authorization, *, typed=False):
        if api_key and not hmac.compare_digest((authorization or "").encode(), ("Bearer " + api_key).encode()):
            raise HTTPException(status_code=401, detail="invalid API key")
        if "model" in request and request["model"] != name:
            raise HTTPException(status_code=404, detail="model not served")
        if not slot.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="engine busy; retry")
        try:
            start = time.perf_counter()
            result = runtime.predict(request)
            return typed_response(result, request, runtime, name, start) if typed else result
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            slot.release()

    @app.post("/v1/unified")
    def native(request: dict[str, Any], authorization: str | None = Header(default=None)):
        return execute(request, authorization)

    @app.post("/v1/predict")
    def predict(request: dict[str, Any], authorization: str | None = Header(default=None)):
        return execute(request, authorization, typed=True)

    @app.post("/v1/decide")
    def decide(request: dict[str, Any], authorization: str | None = Header(default=None)):
        # This explicitly decision-only route mirrors the source service.
        body = {k: v for k, v in request.items() if k in {"model", "state", "text", "questions", "question"}}
        return execute(body, authorization, typed=True)

    @app.post("/v1/extract")
    def extract(request: dict[str, Any], authorization: str | None = Header(default=None)):
        body = {k: v for k, v in request.items() if k in {"model", "state", "text", "types", "threshold"}}
        return execute(body, authorization, typed=True)

    return app


# SPDX-License-Identifier: Apache-2.0
