"""Launch the local moe-tiered-cache WebUI Studio.

Examples
--------
Mock UI (no checkpoint, full endpoint coverage)::

    python examples/studio.py --mock

Load the default Qwen4 preset with the standard checkpoint::

    python examples/studio.py --model-dir D:\\model\\Qwen4-35B-A3B-W4A16-FP8PLE \\
        --preset qwen4_decode_fast

Start empty and load a model from the browser::

    python examples/studio.py --lazy
"""

from __future__ import annotations

import argparse
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def build_parser() -> argparse.ArgumentParser:
    from moe_cache.webui import BUILTIN_PRESETS, DEFAULT_MODEL_DIR

    parser = argparse.ArgumentParser(
        description="Local moe-tiered-cache WebUI Studio",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help=f"checkpoint directory (default preset target: {DEFAULT_MODEL_DIR})",
    )
    parser.add_argument(
        "--preset",
        default="qwen4_decode_fast",
        choices=sorted(BUILTIN_PRESETS),
        help="built-in cache/training preset",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--mock", action="store_true", help="simulated adapter/runtime")
    parser.add_argument(
        "--lazy",
        action="store_true",
        help="serve immediately and load the checkpoint from the browser",
    )
    parser.add_argument("--loader", default=None, choices=["auto", "qwen4", "hf_streaming"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "auto"],
    )
    parser.add_argument(
        "--storage",
        default=None,
        choices=["w4a16", "fp8", "bfloat16", "int4", "int8"],
        help="expert storage mode; preset/checkpoint default when omitted",
    )
    parser.add_argument("--l3-path", default=None)
    parser.add_argument(
        "--l3-mirrors",
        default=None,
        help="Comma-separated L3 NVMe mirror pack paths",
    )
    parser.add_argument("--l1-slots", type=int, default=None)
    parser.add_argument("--l2-gb", type=float, default=None)
    parser.add_argument(
        "--l2-overflow-gb",
        default=None,
        help="pageable L2 overflow: 'auto', a number of GB, or 'off'",
    )
    parser.add_argument(
        "--pin-l2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="pin the L2 host arena",
    )
    parser.add_argument(
        "--l0-int8",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="weight-only INT8 for dense L0 projections",
    )
    parser.add_argument(
        "--native-cuda",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fused packed-expert CUDA GEMV",
    )
    parser.add_argument(
        "--native-forward",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fused W4A16 expert forward on loaded MoE layers",
    )
    parser.add_argument(
        "--load-mtp",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="load the Qwen4 MTP head when present",
    )
    parser.add_argument("--policy", default=None, choices=["2q", "lru"])
    parser.add_argument(
        "--router",
        default=None,
        choices=["topk", "top_p", "cache_affinity"],
    )
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--omp-threads", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="do not open the UI in the default browser",
    )
    parser.add_argument(
        "--browser-delay",
        type=float,
        default=1.5,
        help="seconds to wait before opening the browser",
    )
    return parser


def _parse_overflow_gb(value: Any) -> Any:
    """Normalise the CLI overflow spelling to the public loader type."""

    text = str(value).strip().lower()
    if text in ("", "auto"):
        return "auto"
    if text in ("off", "none", "false", "disabled"):
        return "off"
    try:
        return float(text)
    except ValueError:
        return text


def build_load_options(args: argparse.Namespace) -> Dict[str, Any]:
    """Merge the selected preset with explicit CLI overrides."""

    from moe_cache.webui import BUILTIN_PRESETS, DEFAULT_MODEL_DIR

    options: Dict[str, Any] = dict(BUILTIN_PRESETS.get(args.preset, {}))
    model_dir = args.model_dir or DEFAULT_MODEL_DIR
    options["model_dir"] = str(Path(model_dir))
    if args.loader:
        options["loader"] = args.loader
    if args.device:
        options["device"] = args.device
    if args.dtype:
        options["dtype"] = args.dtype
    if args.storage:
        options["storage_mode"] = args.storage
    if args.l3_path:
        options["l3_path"] = args.l3_path
    if args.l3_mirrors:
        options["l3_mirrors"] = args.l3_mirrors
    if args.l1_slots is not None:
        options["l1_slots"] = int(args.l1_slots)
    if args.l2_gb is not None:
        options["l2_gb"] = float(args.l2_gb)
    if args.l2_overflow_gb is not None:
        options["l2_overflow_gb"] = _parse_overflow_gb(args.l2_overflow_gb)
    if args.pin_l2 is not None:
        options["pin_l2"] = bool(args.pin_l2)
    if args.l0_int8 is not None:
        options["l0_quantize"] = "int8" if args.l0_int8 else "none"
    if args.native_cuda is not None:
        options["native_cuda"] = bool(args.native_cuda)
    if args.native_forward is not None:
        options["native_forward"] = bool(args.native_forward)
    if args.load_mtp is not None:
        options["load_mtp"] = bool(args.load_mtp)
    if args.policy:
        options["policy"] = args.policy
    if args.router:
        options["router_policy"] = args.router
    if args.top_p is not None:
        options["top_p"] = float(args.top_p)
    if args.omp_threads is not None:
        options["omp_threads"] = int(args.omp_threads)
    if args.group_size is not None:
        options["group_size"] = int(args.group_size)
    return options


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError:
        parser.error("uvicorn is required: python -m pip install uvicorn")

    from moe_cache.webui import create_studio_app

    url = f"http://{args.host}:{args.port}"
    app = create_studio_app(
        mock=bool(args.mock),
        default_model_dir=args.model_dir,
        announce_url=url,
    )
    if not args.mock and args.model_dir and not args.lazy:
        options = build_load_options(args)
        print(f"[studio] loading {options['model_dir']} …", flush=True)
        try:
            report = app.state.studio.load_model(options)
        except Exception as exc:  # surface a clean startup failure
            print(f"[studio] load failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return 2
        print(
            f"[studio] ready: {report.get('model_label')} "
            f"({report.get('num_layers', '?')} layers, "
            f"{report.get('num_experts', '?')} experts)",
            flush=True,
        )

    if not args.no_browser:
        browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        target = f"http://{browser_host}:{args.port}"

        def _open() -> None:
            try:
                webbrowser.open(target)
            except Exception:
                pass

        timer = threading.Timer(max(0.0, float(args.browser_delay)), _open)
        timer.daemon = True
        timer.start()

    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
