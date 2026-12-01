"""Native API separate from the existing /v1/systemone contract."""
from __future__ import annotations
import hmac
import threading
from typing import Any
from fastapi import FastAPI, Header, HTTPException


def create_app(runtime, name, api_key=None):
    app = FastAPI(title="Flide Chinese Decision Unified", version="0.1.0")
    # Stateful engine and tokenizer: one in-flight call per engine, no unsafe concurrent access.
    slot = threading.BoundedSemaphore(1)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": name, "backend": runtime.target.backend,
                "device": runtime.target.device, "extraction": runtime.can_extract}

    @app.post("/v1/unified")
    def predict(request: dict[str, Any], authorization: str | None = Header(default=None)):
        if api_key and not hmac.compare_digest((authorization or "").encode(), ("Bearer " + api_key).encode()):
            raise HTTPException(status_code=401, detail="invalid API key")
        if "model" in request and request["model"] != name:
            raise HTTPException(status_code=404, detail="model not served")
        if not slot.acquire(blocking=False):
            raise HTTPException(status_code=429, detail="engine busy; retry")
        try:
            return runtime.predict(request)
        except (ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            slot.release()

    return app


# SPDX-License-Identifier: Apache-2.0
