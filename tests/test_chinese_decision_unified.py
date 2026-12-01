"""CPU contract and planning tests; optional exact SpanHead parity test."""
from types import SimpleNamespace
import pytest
from flide.unified.contract import Limits, normalize_request, task_result
from flide.unified.format import ChineseDecisionFormat, KeepHidden


def test_native_contract_and_candidate_order():
    req = {"text": "左侧输卵管", "question": {"type": "choice", "instructions": "侧别",
           "criteria": {"left": "左", "right": "右"}}, "types": ["部位"]}
    data = normalize_request(req, Limits())
    assert data["state"] == data["text"] == req["text"]
    assert list(data["questions"]["q"]["criteria"]) == ["left", "right"]
    assert task_result({}, []) == {"task": "decision+extraction", "answers": {}, "entities": []}


@pytest.mark.parametrize("bad", [
    {}, {"types": [], "text": "abc"}, {"types": ["x", "x"], "text": "abc"},
    {"types": ["x"], "text": 1}, {"types": ["x"], "text": "abc", "threshold": float("nan")},
    {"types": ["x"], "text": "abc", "threshold": 1.1},
    {"questions": {"x": {"type": "choice", "instructions": "q", "criteria": {"one": "only"}}}},
    {"questions": {"x": {"type": "noul"}}}, {"questions": {}, "question": {}},
    {"images": ["x"], "types": ["x"], "text": "abc"},
])
def test_reject_invalid(bad):
    with pytest.raises(ValueError):
        normalize_request(bad, Limits())


def test_exact_token_prefix():
    class Processor:
        def encode_question(self, state, q):
            return {"input_ids": [11, 22, 33, q["end"]], "options": [("false", "否"), ("true", "是")]}
    fmt = object.__new__(ChineseDecisionFormat)
    fmt.processor = Processor()
    plan = fmt.decision_plan("state", {"a": {"end": 41}, "b": {"end": 42}})
    assert plan.prefix == [11, 22, 33]
    assert [plan.prefix + s for s in plan.suffixes] == [[11, 22, 33, 41], [11, 22, 33, 42]]
    assert plan.tokens == 5
    assert plan.branch_reads(0)[0].positions == (-1,)


def test_hidden_read_keeps_tensor():
    import torch
    h = torch.rand(3, 8)
    out = KeepHidden()(h)
    assert torch.equal(out, h)
    assert out.data_ptr() != h.data_ptr()


def test_server_contract():
    from fastapi.testclient import TestClient
    from flide.unified.server import create_app
    class Runtime:
        target = SimpleNamespace(backend="reference", device="cpu")
        can_extract = True
        def predict(self, request):
            return task_result({"q": {"false": 0.2, "true": 0.8}}, [])
    client = TestClient(create_app(Runtime(), "model", "secret"))
    assert client.get("/health").json()["backend"] == "reference"
    assert client.post("/v1/unified", json={}).status_code == 401
    headers = {"Authorization": "Bearer secret"}
    assert client.post("/v1/unified", json={"model": "other"}, headers=headers).status_code == 404
    assert client.post("/v1/unified", json={}, headers=headers).json()["task"] == "decision+extraction"


def test_original_span_head_chunk_equivalence():
    pytest.importorskip("decision")
    from dataclasses import replace
    import torch
    from decision.modeling import SpanHead
    from decision.processing import ExtractionBatch
    torch.manual_seed(7)
    head = SpanHead(hidden_size=8, max_span_units=3, inner=16, out=4, width_dim=2).eval()
    hidden = torch.randn(1, 6, 8)
    z = torch.zeros(3, dtype=torch.long)
    batch = ExtractionBatch(torch.zeros(1, 6, dtype=torch.long), torch.ones(1, 6, dtype=torch.long),
        z, torch.tensor([1, 2, 3]), torch.tensor([2, 3, 4]), torch.tensor([3, 4, 5]),
        torch.tensor([1, 1, 1]), torch.tensor([0]), torch.tensor([0]), torch.tensor([1]),
        torch.tensor([0]), 1, torch.zeros(3, 2), torch.ones(3, 2, dtype=torch.bool))
    fields = ("span_row", "span_first", "span_last", "span_next", "span_width", "targets", "mask")
    with torch.inference_mode():
        whole = head(hidden, batch)
        parts = [head(hidden, replace(batch, **{k: getattr(batch, k)[i:i+1] for k in fields}))
                 for i in range(3)]
    torch.testing.assert_close(whole, torch.cat(parts), atol=1e-6, rtol=1e-5)


# SPDX-License-Identifier: Apache-2.0


def test_backend_resolution(monkeypatch):
    import torch
    from flide.unified import runtime
    monkeypatch.setattr(runtime.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.version, "hip", "7.2")
    assert runtime.resolve_target("auto", 1) == runtime.Target("rocm", "cuda:1")
    with pytest.raises(RuntimeError, match="installed PyTorch"):
        runtime.resolve_target("cuda")
    monkeypatch.setattr(torch.version, "hip", None)
    assert runtime.resolve_target("auto") == runtime.Target("cuda", "cuda:0")
    with pytest.raises(RuntimeError):
        runtime.resolve_target("rocm")


def test_native_joint_dispatch():
    from flide.unified.runtime import UnifiedRuntime
    from flide.formats import Plan, Read
    class Family:
        def decision_plan(self, state, questions):
            return Plan([], [[11, 12]], (Read("letters"),))
        def extraction_plan(self, text, types):
            return Plan([], [[21, 22]], (Read("span_hidden", positions=(-2, -1)),))
        def decision_answers(self, plan, outputs):
            assert outputs == "decision"
            return {"q": {"false": 0.2, "true": 0.8}}
        def extraction_answers(self, plan, outputs, threshold):
            assert outputs == "extract" and threshold == 0.3
            return [{"text": "左侧", "start": 0, "end": 2, "label": "side", "score": 0.9}]
    class Engine:
        def run_plans(self, plans):
            assert len(plans) == 2
            assert plans[0].suffixes == [[11, 12]] and plans[1].suffixes == [[21, 22]]
            return ["decision", "extract"], {}
    runtime = object.__new__(UnifiedRuntime)
    runtime.limits, runtime.family, runtime.engine = Limits(), Family(), Engine()
    out = runtime.predict({"text": "左侧", "question": {"type": "noul", "instructions": "左侧?"},
                           "types": ["side"], "threshold": 0.3})
    assert out["task"] == "decision+extraction" and out["answers"]["q"]["true"] == 0.8
    assert out["entities"][0]["text"] == "左侧"


def test_original_http_compatibility():
    pytest.importorskip("decision")
    from fastapi.testclient import TestClient
    from flide.unified.server import create_app
    class Runtime:
        target = SimpleNamespace(backend="reference", device="cpu")
        can_extract = True
        limits = Limits()
        config = SimpleNamespace(temperature=1.1, prompt_version="hmm-zh-v1", max_length=16384, max_options=26)
        def predict(self, request):
            data = normalize_request(request, self.limits)
            return task_result({"q": {"false": 0.2, "true": 0.8}} if "questions" in data else None,
                               [] if "types" in data else None)
    client = TestClient(create_app(Runtime(), "model"))
    req = {"text": "左侧", "question": {"type": "noul", "instructions": "左侧?"}, "types": ["side"]}
    response = client.post("/v1/predict", json=req)
    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "model" and data["text"] == "左侧"
    assert data["answers"]["q"]["noul"] == 0.8 and data["entities"] == []
    assert client.post("/v1/decide", json=req).json()["task"] == "decision"
    assert client.post("/v1/extract", json=req).json()["task"] == "extraction"
    assert client.get("/v1/info").json()["can_extract"] is True
