"""`handcraft run`, `replay`, `record`, `tutorial`, `calibrate`, `bench`.

app.py is wiring only, per masterplan §16.1: build the objects, start the threads, run
the loop. All behaviour lives in the modules it connects.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from .config import Config, load
from .control.base import pick_backend
from .control.dry_run import DryRunBackend
from .control.mod_backend import ModBridgeBackend
from .control.safety import SafetyManager
from .logutil import JsonlWriter, get, setup
from .paths import PATHS
from .pipeline import Pipeline, run_session
from .recording import Replay, SessionRecorder, list_sessions, session_path
from .utils.perf import process_metrics
from .vocab import Backend

log = get("app")


# --- backend selection -------------------------------------------------------


def make_backend(config: Config, dry_run: bool = False):
    """Resolve `backend:` and build the controller. `dry_run` forces the safe one."""
    requested = Backend.DRY_RUN if dry_run else config.controls.backend
    reachable = False
    if requested in (Backend.AUTO, Backend.MOD):
        reachable = ModBridgeBackend.probe(config.controls.bridge, timeout=0.35)
    chosen = pick_backend(requested, reachable)
    if chosen is Backend.MOD:
        backend = ModBridgeBackend(config.controls.bridge)
        try:
            backend.open()
        except (OSError, ValueError) as exc:
            log.warning("mod bridge unavailable (%s); falling back to OS input", exc)
            chosen = Backend.OS
        else:
            log.info("backend: mod bridge on 127.0.0.1")
            return chosen, backend
    if chosen is Backend.OS:
        from .control.os_backend import OsBackendConfig, OsInputBackend

        safety_cfg = config.controls.safety
        backend = OsInputBackend(
            OsBackendConfig(
                require_focus=safety_cfg.require_minecraft_focus,
                focus_poll_ms=safety_cfg.focus_poll_ms,
            )
        )
        log.info("backend: OS input injection")
        return chosen, backend
    log.info("backend: dry run (nothing is sent to Minecraft)")
    return chosen, DryRunBackend(log_fn=lambda m: log.info("%s", m))


# --- record / replay ---------------------------------------------------------


def record_session(config: Config, label: str, seconds: float, device: int | None = None) -> Path:
    """Record landmarks to JSONL. No game input is ever sent."""
    from .camera.capture import Camera
    from .tracking.tracker import Tracker
    from .overlay import Overlay, draw_skeleton

    cam = Camera(
        device=config.controls.capture.device if device is None else device,
        width=config.controls.capture.width,
        height=config.controls.capture.height,
        fps=config.controls.capture.fps,
    )
    tracker = Tracker(config.controls)
    overlay = Overlay(cam.width, cam.height)
    path = session_path(PATHS.recordings, label, 1)
    deadline = time.monotonic() + seconds

    with SessionRecorder(path, meta={"label": label, "fps": config.controls.capture.fps}) as rec:
        cam.start()
        try:
            while time.monotonic() < deadline:
                captured = cam.read(timeout=1.0)
                if captured is None:
                    continue
                tracker.submit(captured.image)
                result = tracker.read(timeout=0.2)
                frame = None
                if result is not None:
                    frame = tracker.to_frame(result, captured.image.shape[1])
                    rec.write(frame)
                image = captured.image.copy()
                if frame is not None:
                    draw_skeleton(image, overlay, frame.hands, frame.pose)
                    overlay.draw(image)
                try:
                    import cv2

                    cv2.imshow("HandCraft record", image)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        break
                except Exception:  # noqa: BLE001 - headless
                    pass
        finally:
            cam.stop()
            tracker.close()
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:  # noqa: BLE001
                pass
    log.info("recorded %d frames to %s", rec.frames, path)
    return path


def replay_session(config: Config, path: Path, speed: float, backend_name: str = "replay") -> None:
    """Push a recorded session through the whole pipeline. No webcam, no game."""
    replay = Replay(path, speed=speed)
    if not len(replay):
        raise SystemExit(f"{path} contains no frames")
    _chosen, backend = make_backend(config, dry_run=True)
    pipeline = Pipeline(config)
    safety = SafetyManager(config)
    pipeline.attach_safety(safety)
    safety.register(backend)
    safety.arm()
    started = time.perf_counter()
    decisions = run_session(pipeline, replay, backend)
    elapsed = time.perf_counter() - started
    backend.release_all()

    actions: dict[str, int] = {}
    for d in decisions:
        for a in d.action.actions:
            actions[a.value] = actions.get(a.value, 0) + 1
    print(f"\nreplayed {len(decisions)} frames from {path.name} in {elapsed:.2f}s "
          f"({elapsed / max(len(decisions), 1) * 1000:.2f} ms/frame)")
    print("actions:", actions or "none")
    print()
    print(pipeline.metrics.render())
    print()
    print("process:", process_metrics())


# --- live loop ---------------------------------------------------------------


def run_live(config: Config, dry_run: bool, record: str | None = None) -> int:
    """The live path: camera -> tracker -> pipeline -> backend, with the overlay.

    Requires a display. Everything here is wiring; the work is in the modules.
    """
    try:
        import cv2
    except ImportError:
        log.error("opencv is required for the live loop")
        return 1

    from .camera.capture import Camera, CameraUnavailable
    from .overlay import Beep, Overlay, draw_skeleton, log_decision
    from .tracking.tracker import Tracker

    chosen, backend = make_backend(config, dry_run=dry_run)
    pipeline = Pipeline(config)
    safety = SafetyManager(config)
    pipeline.attach_safety(safety)
    safety.register(backend)
    safety.install()  # hotkey + atexit + signal handlers
    if isinstance(backend, ModBridgeBackend):
        backend.on_state = lambda s: setattr(pipeline.context, "state", s)

    cam = Camera(
        device=config.controls.capture.device,
        width=config.controls.capture.width,
        height=config.controls.capture.height,
        fps=config.controls.capture.fps,
    )
    tracker = Tracker(config.controls)
    overlay = Overlay(cam.width, cam.height)
    writer = JsonlWriter(PATHS.root / config.controls.logging.path) if config.controls.logging.jsonl else None
    recorder = (
        SessionRecorder(session_path(PATHS.recordings, record, 1), meta={"label": record})
        if record
        else None
    )
    beep = Beep()

    print(f"HandCraft running. backend={chosen.value} armed={safety.state.value}")
    print(f"Press F10 to release everything and stop. 'q' or Esc to quit.")
    if not safety.armed:
        print("Control starts DISARMED. Hold both open palms for 1s to arm.")

    try:
        cam.start()
    except CameraUnavailable as exc:
        log.error("%s", exc)
        safety.note_camera_failure(str(exc))
        return 1

    last_dt = 0.0
    try:
        with safety.guard():
            while True:
                captured = cam.read(timeout=1.0)
                if captured is None:
                    if cam.error:
                        safety.note_camera_failure(cam.error)
                        return 1
                    continue
                tracker.submit(captured.image)
                result = tracker.read(timeout=0.25)
                if result is None:
                    continue
                dt = captured.t - last_dt if last_dt else 1.0 / config.controls.capture.fps
                last_dt = captured.t
                frame = tracker.to_frame(result, captured.image.shape[0] and cam.width)
                decision = pipeline.process(frame, frame_width=cam.width)
                pipeline.dispatch(decision, backend)

                hand_ok = frame.has_hands
                pose_ok = frame.has_pose
                safety.check_tracking(hand_ok, pose_ok, captured.t)
                if recorder is not None:
                    recorder.write(frame)
                if writer is not None:
                    log_decision(writer, decision, chosen.value)

                image = captured.image.copy()
                draw_skeleton(image, overlay, frame.hands, frame.pose)
                overlay.render(image, decision, pipeline.metrics, safety, pipeline.context, chosen.value)
                cv2.imshow("HandCraft", image)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):
                    break
                if key == ord("a"):
                    safety.toggle()
                    beep.tone(880 if safety.armed else 440)
                if key == ord("r"):
                    pipeline.reset()
    finally:
        safety.disarm(reason=__import__("handcraft.control.safety", fromlist=["SafetyReason"]).SafetyReason.EXIT)
        cam.stop()
        tracker.close()
        backend.close()
        if recorder is not None:
            recorder.close()
        if writer is not None:
            writer.close()
        beep.close()
        cv2.destroyAllWindows()
    print()
    print(pipeline.metrics.render())
    return 0


# --- calibration -------------------------------------------------------------


def calibrate(config: Config, name: str, seconds: float = 5.0) -> int:
    """Record a neutral pose and reach, then write a calibration profile."""
    try:
        import cv2
    except ImportError:
        log.error("opencv is required for calibration")
        return 1

    from .calibration import Calibrator, span_for_cursor, span_for_look
    from .camera.capture import Camera, CameraUnavailable
    from .overlay import Overlay, draw_skeleton
    from .tracking.tracker import Tracker

    cal = Calibrator(config)
    cam = Camera(
        device=config.controls.capture.device,
        width=config.controls.capture.width,
        height=config.controls.capture.height,
    )
    tracker = Tracker(config.controls)
    overlay = Overlay(cam.width, cam.height)
    engine = None

    from .features.engine import FeatureEngine

    engine = FeatureEngine(config.thresholds)
    phases = [
        (seconds * 0.4, "Relax your arms. This is your neutral pose."),
        (seconds * 0.3, "Raise your right hand as high as comfortable."),
        (seconds * 0.3, "Reach left, then right, as far as comfortable."),
    ]

    try:
        cam.start()
    except CameraUnavailable as exc:
        log.error("%s", exc)
        return 1

    try:
        for duration, prompt in phases:
            print(prompt)
            deadline = time.monotonic() + duration
            while time.monotonic() < deadline:
                captured = cam.read(timeout=1.0)
                if captured is None:
                    continue
                tracker.submit(captured.image)
                result = tracker.read(timeout=0.2)
                if result is None:
                    continue
                frame = tracker.to_frame(result, cam.width)
                features = engine.process(frame, frame_width=cam.width)
                cal.add(features, frame.hands)
                image = captured.image.copy()
                draw_skeleton(image, overlay, frame.hands, frame.pose)
                cv2.putText(
                    image, prompt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 220, 80), 2, cv2.LINE_AA
                )
                cv2.imshow("HandCraft calibrate", image)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    return 1
    finally:
        cam.stop()
        tracker.close()
        cv2.destroyAllWindows()

    try:
        result = cal.finish()
    except ValueError as exc:
        log.error("%s", exc)
        return 1

    profile = dict(result.profile)
    profile["_look_span"] = span_for_look(result.rom)
    profile["_cursor_span"] = span_for_cursor(result.rom)
    path = cal.save(name, profile)
    print()
    for key, value in result.scorecard().items():
        print(f"  {key}: {value}")
    print(f"\nsaved profile to {path}")
    print("Use it with:  handcraft run --profile " + name)
    return 0


# --- benchmark ---------------------------------------------------------------


def benchmark(config: Config, seconds: float = 5.0) -> int:
    """Measure capture and inference latency on the real camera.

    This is where the README's p50/p95 numbers come from, so it reports exactly what it
    measured and never a placeholder.
    """
    try:
        import cv2
    except ImportError:
        log.error("opencv is required")
        return 1

    from .camera.capture import Camera, CameraUnavailable
    from .overlay import Overlay, draw_skeleton
    from .tracking.tracker import Tracker
    from .utils.perf import Metrics, Stopwatch

    metrics = Metrics()
    camera = Camera(
        device=config.controls.capture.device,
        width=config.controls.capture.width,
        height=config.controls.capture.height,
    )
    tracker = Tracker(config.controls, smooth=False)
    engine = FeatureEngine(config.thresholds)
    pipeline = Pipeline(config)

    try:
        camera.start()
    except CameraUnavailable as exc:
        log.error("%s", exc)
        return 1

    overlay = Overlay(camera.width, camera.height)
    deadline = time.monotonic() + seconds
    capture_ms: list[float] = []
    try:
        while time.monotonic() < deadline:
            captured = camera.read(timeout=1.0)
            if captured is None:
                continue
            sw = Stopwatch()
            tracker.submit(captured.image)
            sw.mark("submit")
            result = tracker.read(timeout=0.5)
            if result is None:
                continue
            sw.mark("inference")
            frame = tracker.to_frame(result, camera.width)
            engine.process(frame, frame_width=camera.width)
            sw.mark("features")
            decision = pipeline.process(frame, frame_width=camera.width)
            sw.mark("action")
            metrics.record_tick(sw, captured.t)
            capture_ms.append((time.perf_counter() - sw._t0) * 0 + sw.total_ms)

            image = captured.image.copy()
            draw_skeleton(image, overlay, frame.hands, frame.pose)
            cv2.putText(
                image,
                f"bench  {camera.fps:4.1f} fps   e2e {metrics.total.quantile(50):5.1f} ms",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (80, 220, 80),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("HandCraft bench", image)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    finally:
        camera.stop()
        tracker.close()
        cv2.destroyAllWindows()

    print()
    print(f"camera {camera.fps:.1f} fps, {camera.frames_read} frames in {seconds:.0f}s")
    print(metrics.render())
    print("process:", process_metrics())
    return 0
