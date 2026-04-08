"""cooking pipeline: orchestrates frame capture → VLM → caption buffer → LLM → output."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from edgechef.capture.frame_sampler import CapturedFrame, FrameSampler, FrameSamplerConfig
from edgechef.models.llm_reasoner import BaseLLMReasoner, ReasoningResult
from edgechef.models.vlm_captioner import BaseCaptioner, CaptionResult
from edgechef.pipeline.caption_buffer import CaptionBuffer
from edgechef.pipeline.prompt_builder import PromptBuilder
from edgechef.safety.detector import BaseHazardDetector, DetectionResult


@dataclass
class PipelineConfig:
    """configuration for the cooking pipeline."""

    # camera
    camera_device: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    capture_fps: float = 0.5

    # buffer
    buffer_capacity: int = 30
    compaction_trigger: int = 25
    compaction_size: int = 10

    # prompts / recipes
    prompts_dir: str = "configs/prompts"
    recipes_dir: str = "configs/recipes"
    recipe_id: str | None = None

    # reasoning cycle: how often (in seconds) to call the LLM
    reasoning_interval: float = 4.0

    # paths for disk frame saving (None = disabled)
    frame_save_dir: str | None = None

    # fast-path CV detector
    detector_fps: float = 2.0
    alert_debounce_s: float = 3.0


@dataclass
class PipelineState:
    """runtime state exposed to the UI and TTS layer."""

    latest_caption: str = ""
    latest_guidance: str = ""
    latest_alert: DetectionResult | None = None
    caption_latency_ms: float = 0.0
    llm_latency_ms: float = 0.0
    frame_count: int = 0
    is_running: bool = False
    last_updated: float = field(default_factory=time.time)


GuidanceCallback = Callable[[ReasoningResult], None]
CaptionCallback = Callable[[CaptionResult], None]
AlertCallback = Callable[[DetectionResult], None]


class CookingPipeline:
    """two-thread pipeline for real-time cooking guidance.

    - capture thread: grabs frames from camera → VLM captioner → caption buffer
    - reasoning thread: periodically builds prompt from buffer → LLM → guidance

    both threads share a PipelineState object that the UI polls.

    example:
        >>> from edgechef.models.vlm_captioner import MockCaptioner
        >>> from edgechef.models.llm_reasoner import MockLLMReasoner
        >>> pipeline = CookingPipeline(
        ...     config=PipelineConfig(recipe_id="pasta_marinara"),
        ...     captioner=MockCaptioner(),
        ...     reasoner=MockLLMReasoner(),
        ...     sampler=FrameSampler(FrameSamplerConfig(device=0, fps=0.5)),
        ... )
        >>> pipeline.start()
        >>> # ... pipeline runs until stop() is called
        >>> pipeline.stop()
    """

    def __init__(
        self,
        config: PipelineConfig,
        captioner: BaseCaptioner,
        reasoner: BaseLLMReasoner,
        sampler: FrameSampler | None = None,
        detector: BaseHazardDetector | None = None,
    ) -> None:
        self._config = config
        self._captioner = captioner
        self._reasoner = reasoner
        self._detector = detector

        if sampler is None:
            sampler_config = FrameSamplerConfig(
                device=config.camera_device,
                width=config.camera_width,
                height=config.camera_height,
                fps=config.capture_fps,
                save_dir=config.frame_save_dir,
            )
            self._sampler = FrameSampler(sampler_config)
        else:
            self._sampler = sampler

        self._buffer = CaptionBuffer(
            capacity=config.buffer_capacity,
            compaction_trigger=config.compaction_trigger,
            compaction_size=config.compaction_size,
        )

        self._prompt_builder = PromptBuilder(
            prompts_dir=config.prompts_dir,
            recipes_dir=config.recipes_dir,
        )
        if config.recipe_id:
            self._prompt_builder.load_recipe(config.recipe_id)

        # wire compactor: uses LLM to summarize old captions
        self._buffer.set_compactor(self._compact_captions)

        self.state = PipelineState()

        self._stop_event = threading.Event()
        self._capture_thread: threading.Thread | None = None
        self._reasoning_thread: threading.Thread | None = None
        self._detector_thread: threading.Thread | None = None

        # optional callbacks for external listeners (e.g. UI via SSE)
        self._guidance_callbacks: list[GuidanceCallback] = []
        self._caption_callbacks: list[CaptionCallback] = []
        self._alert_callbacks: list[AlertCallback] = []

        # per-class debounce: tracks last time each hazard was reported
        self._last_alert_time: dict[str, float] = {}

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """start the capture and reasoning threads."""
        if self.state.is_running:
            return

        self._stop_event.clear()
        self._sampler.start()
        self.state.is_running = True

        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="pipeline-capture"
        )
        self._reasoning_thread = threading.Thread(
            target=self._reasoning_loop, daemon=True, name="pipeline-reasoning"
        )
        self._capture_thread.start()
        self._reasoning_thread.start()

        if self._detector is not None:
            self._detector_thread = threading.Thread(
                target=self._detector_loop, daemon=True, name="pipeline-detector"
            )
            self._detector_thread.start()

    def stop(self) -> None:
        """stop all threads and release resources."""
        self._stop_event.set()
        self._sampler.stop()
        self.state.is_running = False

        for thread in (self._capture_thread, self._reasoning_thread, self._detector_thread):
            if thread is not None:
                thread.join(timeout=10.0)

        self._capture_thread = None
        self._reasoning_thread = None
        self._detector_thread = None

    # ------------------------------------------------------------------
    # callbacks
    # ------------------------------------------------------------------

    def add_guidance_callback(self, cb: GuidanceCallback) -> None:
        """register a callback invoked whenever new LLM guidance arrives."""
        self._guidance_callbacks.append(cb)

    def add_caption_callback(self, cb: CaptionCallback) -> None:
        """register a callback invoked whenever a new caption is produced."""
        self._caption_callbacks.append(cb)

    def add_alert_callback(self, cb: AlertCallback) -> None:
        """register a callback invoked whenever a hazard is detected."""
        self._alert_callbacks.append(cb)

    # ------------------------------------------------------------------
    # threads
    # ------------------------------------------------------------------

    def _capture_loop(self) -> None:
        """capture frames from the sampler and produce captions."""
        while not self._stop_event.is_set():
            captured: CapturedFrame | None = self._sampler.get_frame(timeout=1.0)
            if captured is None:
                continue

            try:
                result = self._captioner.caption(captured.frame)
            except Exception:  # noqa: BLE001
                continue

            self._buffer.add(
                text=result.caption,
                timestamp=captured.timestamp,
                frame_index=captured.frame_index,
            )
            self.state.latest_caption = result.caption
            self.state.caption_latency_ms = result.latency_ms
            self.state.frame_count = captured.frame_index + 1
            self.state.last_updated = time.time()

            for cb in self._caption_callbacks:
                try:
                    cb(result)
                except Exception:  # noqa: BLE001
                    pass

    def _reasoning_loop(self) -> None:
        """periodically call the LLM with the current buffer context."""
        while not self._stop_event.is_set():
            # wait until at least one caption exists
            if len(self._buffer) == 0:
                time.sleep(0.5)
                continue

            system_prompt = self._prompt_builder.build_system_prompt()
            user_message = self._prompt_builder.build_user_message(self._buffer)

            try:
                result = self._reasoner.reason(system_prompt, user_message)
            except Exception:  # noqa: BLE001
                time.sleep(self._config.reasoning_interval)
                continue

            self.state.latest_guidance = result.text
            self.state.llm_latency_ms = result.latency_ms
            self.state.last_updated = time.time()

            for cb in self._guidance_callbacks:
                try:
                    cb(result)
                except Exception:  # noqa: BLE001
                    pass

            # wait before the next reasoning cycle
            self._stop_event.wait(timeout=self._config.reasoning_interval)

    def _detector_loop(self) -> None:
        """fast-path CV loop: runs hazard detector at detector_fps with per-class debounce."""
        interval = 1.0 / self._config.detector_fps
        next_run = time.monotonic()

        while not self._stop_event.is_set():
            now = time.monotonic()
            if now < next_run:
                time.sleep(min(next_run - now, 0.05))
                continue

            captured: CapturedFrame | None = self._sampler.get_frame(timeout=0.1)
            if captured is None:
                next_run += interval
                continue

            try:
                result = self._detector.detect(captured.frame)  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                next_run += interval
                continue

            if result is not None and self._is_alert_allowed(result):
                self._last_alert_time[result.hazard.value] = time.time()
                self.state.latest_alert = result
                self.state.last_updated = time.time()
                for cb in self._alert_callbacks:
                    try:
                        cb(result)
                    except Exception:  # noqa: BLE001
                        pass

            next_run += interval

    def _is_alert_allowed(self, result: DetectionResult) -> bool:
        """return True if the hazard has not been reported within the debounce window."""
        last = self._last_alert_time.get(result.hazard.value, 0.0)
        return (time.time() - last) >= self._config.alert_debounce_s

    # ------------------------------------------------------------------
    # compaction helper
    # ------------------------------------------------------------------

    def _compact_captions(self, items: list) -> str:  # type: ignore[type-arg]
        """summarize oldest captions via LLM (used as buffer compactor)."""
        prompt = self._prompt_builder.build_compaction_prompt(items)
        try:
            return self._reasoner.summarize(prompt)
        except Exception:  # noqa: BLE001
            # fallback: simple concatenation if LLM is unavailable
            return " | ".join(item.data.text for item in items)

    # ------------------------------------------------------------------
    # context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> CookingPipeline:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()
