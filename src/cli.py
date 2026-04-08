"""edgechef cli: start the cooking pipeline from the command line."""

from __future__ import annotations

import argparse
import signal
import sys
from pathlib import Path

import uvicorn
import yaml


def _load_settings(settings_path: str) -> dict:
    path = Path(settings_path)
    if not path.exists():
        return {}
    with path.open() as f:
        return yaml.safe_load(f) or {}


def _warmup(captioner: object, reasoner: object) -> None:
    """fire one dummy request to each service to eliminate cold-start latency."""
    import numpy as np
    from edgechef.models.vlm_captioner import MockCaptioner
    from edgechef.models.llm_reasoner import MockLLMReasoner

    if isinstance(captioner, MockCaptioner) or isinstance(reasoner, MockLLMReasoner):
        return  # nothing to warm up in mock mode

    print("  warming up VLM … ", end="", flush=True)
    try:
        captioner.caption(np.zeros((64, 64, 3), dtype=np.uint8))  # type: ignore[union-attr]
        print("ok")
    except Exception as e:  # noqa: BLE001
        print(f"warning: {e}")

    print("  warming up LLM … ", end="", flush=True)
    try:
        reasoner.summarize("warm up")  # type: ignore[union-attr]
        print("ok")
    except Exception as e:  # noqa: BLE001
        print(f"warning: {e}")


def _build_pipeline(args: argparse.Namespace, settings: dict) -> tuple:
    """construct pipeline, tts, and fastapi app from args + settings."""
    from edgechef.audio.tts import create_tts
    from edgechef.models.llm_reasoner import LLMReasoner, MockLLMReasoner
    from edgechef.models.vlm_captioner import MockCaptioner, VLMCaptioner
    from edgechef.pipeline.cooking_pipeline import CookingPipeline, PipelineConfig
    from edgechef.safety.detector import MockHazardDetector, TensorRTHazardDetector
    from edgechef.ui.app import create_app

    cam_cfg = settings.get("camera", {})
    buf_cfg = settings.get("buffer", {})
    alert_cfg = settings.get("alerts", {})
    srv_cfg = settings.get("server", {})
    tts_cfg = settings.get("tts", {})
    cv_cfg = settings.get("models", {}).get("cv", {})

    config = PipelineConfig(
        camera_device=args.camera if args.camera is not None else cam_cfg.get("device", 0),
        camera_width=cam_cfg.get("width", 1280),
        camera_height=cam_cfg.get("height", 720),
        capture_fps=cam_cfg.get("fps_slow_path", 0.5),
        buffer_capacity=buf_cfg.get("capacity", 30),
        compaction_trigger=buf_cfg.get("compaction_trigger", 25),
        compaction_size=buf_cfg.get("compaction_size", 10),
        prompts_dir=args.prompts_dir,
        recipes_dir=args.recipes_dir,
        recipe_id=args.recipe,
        reasoning_interval=args.reasoning_interval,
        detector_fps=cam_cfg.get("fps_fast_path", 2.0),
        alert_debounce_s=alert_cfg.get("debounce_seconds", 3.0),
    )

    if args.mock:
        captioner = MockCaptioner()
        reasoner = MockLLMReasoner()
        detector = MockHazardDetector()
    else:
        vlm_cfg = settings.get("models", {}).get("vlm", {})
        llm_cfg = settings.get("models", {}).get("llm", {})
        captioner = VLMCaptioner(
            base_url=args.vlm_url or "http://localhost:8899",
            max_tokens=vlm_cfg.get("max_tokens", 100),
        )
        reasoner = LLMReasoner(
            base_url=args.llm_url or "http://localhost:11434",
            max_tokens=llm_cfg.get("max_tokens", 150),
            temperature=llm_cfg.get("temperature", 0.7),
        )
        engine_path = cv_cfg.get("engine_path", "models/hazard_detector.engine")
        detector = TensorRTHazardDetector(
            engine_path=engine_path,
            confidence_threshold=cv_cfg.get("confidence_threshold", 0.8),
        ) if Path(engine_path).exists() else None

    tts = (
        create_tts(
            engine=tts_cfg.get("engine", "auto"),
            model=tts_cfg.get("voice", "en_US-amy-medium"),
        )
        if not args.no_audio
        else create_tts("null")
    )

    if not args.mock:
        print("warming up models:")
        _warmup(captioner, reasoner)

    pipeline = CookingPipeline(config=config, captioner=captioner, reasoner=reasoner, detector=detector)
    app = create_app(pipeline=pipeline, tts=tts)

    host = args.host or srv_cfg.get("host", "0.0.0.0")
    port = args.port or srv_cfg.get("port", 8000)

    return pipeline, app, host, port


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="edgechef",
        description="EdgeChef: real-time multimodal cooking assistant",
    )

    parser.add_argument(
        "--recipe",
        "-r",
        default=None,
        help="recipe id to load (e.g. pasta_marinara)",
    )
    parser.add_argument(
        "--camera",
        "-c",
        type=int,
        default=None,
        help="camera device index (default: 0)",
    )
    parser.add_argument(
        "--vlm-url",
        default=None,
        help="VLM container API base URL (default: http://localhost:8899)",
    )
    parser.add_argument(
        "--llm-url",
        default=None,
        help="LLM container API base URL (default: http://localhost:11434)",
    )
    parser.add_argument(
        "--host",
        default=None,
        help="web server host (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=None,
        help="web server port (default: 8000)",
    )
    parser.add_argument(
        "--settings",
        default="configs/settings.yaml",
        help="path to settings.yaml (default: configs/settings.yaml)",
    )
    parser.add_argument(
        "--prompts-dir",
        default="configs/prompts",
        help="path to prompt templates directory",
    )
    parser.add_argument(
        "--recipes-dir",
        default="configs/recipes",
        help="path to recipes directory",
    )
    parser.add_argument(
        "--reasoning-interval",
        type=float,
        default=4.0,
        help="seconds between LLM reasoning calls (default: 4.0)",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="use mock VLM and LLM (no containers required)",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="disable TTS audio output",
    )

    args = parser.parse_args()
    settings = _load_settings(args.settings)
    pipeline, app, host, port = _build_pipeline(args, settings)

    print(f"starting edgechef on http://{host}:{port}")
    if args.mock:
        print("  mode: mock (no VLM/LLM containers needed)")
    if args.recipe:
        print(f"  recipe: {args.recipe}")

    pipeline.start()

    def _shutdown(sig: int, frame: object) -> None:  # noqa: ARG001
        print("\nstopping pipeline…")
        pipeline.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
