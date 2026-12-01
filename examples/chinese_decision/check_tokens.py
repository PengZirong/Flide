"""Check actual checkpoint prompt/token parity without loading model weights."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from decision.processing import DecisionProcessor
from flide.unified.contract import Limits, normalize_request
from flide.unified.format import ChineseDecisionFormat


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="local model directory with tokenizer and decision_config.json")
    p.add_argument("--requests", default=str(Path(__file__).with_name("requests.jsonl")))
    args = p.parse_args()
    original = DecisionProcessor.from_pretrained(args.model)
    fmt = ChineseDecisionFormat(args.model)
    assert original.letter_ids == fmt.letter_ids
    count = 0
    for line in Path(args.requests).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = normalize_request(json.loads(line), Limits())
        if "questions" not in data:
            continue
        plan = fmt.decision_plan(data["state"], data["questions"])
        for question, suffix in zip(data["questions"].values(), plan.suffixes, strict=True):
            expected = original.encode_question(data["state"], question)["input_ids"]
            if list(plan.prefix) + list(suffix) != list(expected):
                raise RuntimeError("token parity mismatch")
            count += 1
    if not count:
        raise RuntimeError("no decision questions to check")
    print(f"PASS: {count} original decision prompts, all token IDs and A-Z IDs match")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
