"""flide-unified --model PATH --backend auto|cuda|rocm|mlx|reference."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from .contract import Limits
from .runtime import build_runtime


def main(argv=None):
    p = argparse.ArgumentParser(prog="flide-unified")
    p.add_argument("--config", help="JSON object; explicit CLI arguments override defaults")
    p.add_argument("--model", help="local checkpoint or HF repository")
    p.add_argument("--name", help="served name (default: model basename)")
    p.add_argument("--backend", choices=("auto", "cuda", "rocm", "mlx", "reference"), default="auto")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--reference-device", default="cpu")
    p.add_argument("--dtype", choices=("bfloat16", "float16", "float32"))
    p.add_argument("--quantize", choices=("int8", "fp8"))
    p.add_argument("--budget", type=int)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    for name, value in vars(Limits()).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=value)
    initial, _ = p.parse_known_args(argv)
    if initial.config:
        cfg = json.loads(Path(initial.config).read_text(encoding="utf-8"))
        if not isinstance(cfg, dict):
            p.error("config must be a JSON object")
        allowed = {a.dest: a for a in p._actions if a.dest not in ("help", "config")}
        if set(cfg) - set(allowed):
            p.error("unknown config keys: " + ", ".join(sorted(set(cfg) - set(allowed))))
        for key, value in cfg.items():
            action = allowed[key]
            if value is not None and action.choices and value not in action.choices:
                p.error(f"invalid config value for {key}: {value!r}")
            if value is not None and action.type is int and type(value) is not int:
                p.error(f"{key} must be an integer")
        p.set_defaults(**cfg)
    args = p.parse_args(argv)
    if not args.model:
        p.error("--model or config.model is required")
    if args.budget is not None and args.budget <= 0:
        p.error("--budget must be positive")
    limits = Limits(**{k: getattr(args, k) for k in vars(Limits())})
    runtime = build_runtime(args.model, args.backend, args.device_id, args.reference_device,
        limits=limits, dtype=args.dtype, quantize=args.quantize, budget=args.budget)
    from .server import create_app
    import uvicorn
    app = create_app(runtime, args.name or Path(args.model).name, os.environ.get("FLIDE_API_KEY"))
    uvicorn.run(app, host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: Apache-2.0
