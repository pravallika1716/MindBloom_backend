"""
app/video/capture.py

Handles webcam/video-file capture using OpenCV.

Responsibilities:
- Open webcam or video file
- Read frames continuously
- Convert BGR -> RGB
- Track frame dimensions and statistics
- Stop after the configured duration
- Release the camera safely
- Handle bad frames without crashing the whole pipeline
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import Iterator, Optional

import cv2
import numpy as np

from app.video.config import SESSION_DURATION_SECONDS, TARGET_FPS
from app.video.camera_permission import (
    ensure_camera_authorization,
    get_macos_camera_authorization_status,
    AV_AUTH_STATUS_AUTHORIZED,
)

logger = logging.getLogger(__name__)


class CameraError(Exception):
    """Raised when the capture device cannot be opened."""


class CameraPermissionError(CameraError):
    """Raised when camera access is denied or not authorized by the operating system."""


@dataclass
class FrameResult:
    """Result of processing one captured frame."""

    index: int
    timestamp: float
    rgb_frame: Optional[np.ndarray]

    width: int = 0
    height: int = 0
    valid: bool = True
    error: Optional[str] = None


@dataclass
class CaptureStats:
    """Statistics collected during a capture session."""

    total_frames: int = 0
    invalid_frames: int = 0
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    backend_name: Optional[str] = None
    timestamp_source: str = "live_monotonic"
    timestamp_reliable: bool = True
    timestamp_anomaly_count: int = 0
    limitations: Optional[str] = None


class VideoCaptureSession:
    """
    Thin wrapper around cv2.VideoCapture.

    Example:

        with VideoCaptureSession(source=0, duration_seconds=10) as session:
            for frame in session.frames():
                ...
    """

    def __init__(
        self,
        source: int | str = 0,
        duration_seconds: int = SESSION_DURATION_SECONDS,
        target_fps: int = TARGET_FPS,
        realtime_pacing: Optional[bool] = None,
    ):
        self.source = source

        # Main duration property used by the current implementation.
        self.duration_seconds = max(1, int(duration_seconds))

        # Compatibility alias.
        # Some older code may expect `session.duration`.
        self.duration = self.duration_seconds

        self.target_fps = max(1, int(target_fps))

        self._min_frame_interval = 1.0 / self.target_fps

        is_live_device = isinstance(source, int) or (
            isinstance(source, str) and source.strip().isdigit()
        )
        self.is_live_device = is_live_device
        self.realtime_pacing = is_live_device if realtime_pacing is None else bool(realtime_pacing)

        self._cap: Optional[cv2.VideoCapture] = None

        self.stats = CaptureStats()

        self.width = 0
        self.height = 0
        self.header_fps: Optional[float] = None

    # ============================================================
    # CONTEXT MANAGER
    # ============================================================

    def __enter__(self) -> "VideoCaptureSession":
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

        # Do not suppress exceptions.
        return False

    # ============================================================
    # OPEN CAMERA / VIDEO
    # ============================================================

    def open(self) -> None:
        """
        Open the configured webcam or video file.
        """

        logger.info(
            "Attempting to open video source: %s",
            self.source,
        )

        is_live_device = isinstance(self.source, int) or (
            isinstance(self.source, str) and self.source.strip().isdigit()
        )

        if is_live_device:
            authorized, status_desc, guidance = ensure_camera_authorization(probe_on_main=False)
            if not authorized:
                msg = f"Camera authorization failure: {status_desc}"
                if guidance:
                    msg += f" {guidance}"
                logger.error(msg)
                raise CameraPermissionError(msg)

        try:
            cap = cv2.VideoCapture(self.source)
        except Exception as exc:
            raise CameraError(
                f"OpenCV could not create video capture for "
                f"source '{self.source}': {exc}"
            ) from exc

        if not cap.isOpened():
            cap.release()

            if is_live_device and get_macos_camera_authorization_status() != AV_AUTH_STATUS_AUTHORIZED:
                raise CameraPermissionError(
                    f"Could not open video source '{self.source}': macOS camera authorization is not granted. "
                    "Please enable camera permissions in System Settings > Privacy & Security > Camera."
                )

            raise CameraError(
                f"Could not open video source '{self.source}'. "
                f"Check that the camera is connected, camera permissions "
                f"are enabled, or the video file path is valid."
            )

        self._cap = cap

        self.width = int(
            cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        ) or 0

        self.height = int(
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        ) or 0

        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        self.header_fps = (
            float(raw_fps)
            if isinstance(raw_fps, (int, float)) and math.isfinite(raw_fps) and 1.0 <= raw_fps <= 240.0
            else None
        )
        backend_name = None
        if hasattr(cap, "getBackendName"):
            try:
                backend_name = str(cap.getBackendName())
            except Exception:
                backend_name = None

        self.stats = CaptureStats(
            started_at=time.monotonic(),
            backend_name=backend_name,
            timestamp_source="live_monotonic" if self.realtime_pacing else "container_pos_msec",
            timestamp_reliable=True,
        )

        logger.info(
            "VideoCaptureSession opened "
            "source=%s resolution=%sx%s duration=%ss target_fps=%s",
            self.source,
            self.width,
            self.height,
            self.duration_seconds,
            self.target_fps,
        )

    # ============================================================
    # RELEASE CAMERA
    # ============================================================

    def release(self) -> None:
        """
        Release the webcam/video source safely.
        """

        if self._cap is None:
            return

        try:
            self._cap.release()

        except Exception as exc:
            logger.warning(
                "Error while releasing video capture: %s",
                exc,
            )

        finally:
            self._cap = None

            self.stats.ended_at = time.monotonic()

            logger.info(
                "VideoCaptureSession released. "
                "total_frames=%s invalid_frames=%s",
                self.stats.total_frames,
                self.stats.invalid_frames,
            )

    # ============================================================
    # FRAME GENERATOR
    # ============================================================

    def frames(self) -> Iterator[FrameResult]:
        """
        Read frames until:

        1. Session duration is reached
        2. A video file reaches its end
        3. The capture source becomes unavailable

        Individual bad frames do not crash the session.
        """

        if self._cap is None:
            raise CameraError(
                "Video capture session has not been opened. "
                "Use `with VideoCaptureSession(...)` or call `.open()` first."
            )

        start = (
            self.stats.started_at
            if self.stats.started_at is not None
            else time.monotonic()
        )

        index = 0
        raw_frame_idx = 0
        last_read_time = 0.0
        prev_pos_msec: Optional[float] = None
        last_yielded_ts: Optional[float] = None
        consecutive_read_failures = 0

        logger.info(
            "Starting frame capture for %s seconds (realtime_pacing=%s)...",
            self.duration_seconds,
            self.realtime_pacing,
        )

        while True:
            if self.realtime_pacing:
                # ----------------------------------------------------
                # Live webcam: wall-clock duration & pacing
                # ----------------------------------------------------
                now = time.monotonic()
                elapsed = now - start

                if elapsed >= self.duration_seconds:
                    logger.info(
                        "Session duration reached: %.2f seconds",
                        elapsed,
                    )
                    break

                since_last_read = now - last_read_time
                if since_last_read < self._min_frame_interval:
                    sleep_time = self._min_frame_interval - since_last_read
                    time.sleep(max(0, sleep_time))

            # ----------------------------------------------------
            # Read frame
            # ----------------------------------------------------

            try:
                ret, frame_bgr = self._cap.read()
            except Exception as exc:
                logger.warning(
                    "OpenCV read() raised an exception: %s",
                    exc,
                )
                ret = False
                frame_bgr = None

            if self.realtime_pacing:
                last_read_time = time.monotonic()
                timestamp = last_read_time - start
            else:
                if not ret or frame_bgr is None:
                    if self.stats.total_frames == 0:
                        raise CameraError(
                            f"Video file '{self.source}' contains no readable frames."
                        )
                    logger.info("Video file reached EOF cleanly after %s frames.", self.stats.total_frames)
                    break

                raw_pos_msec = self._cap.get(cv2.CAP_PROP_POS_MSEC)
                pos_valid = (
                    isinstance(raw_pos_msec, (int, float))
                    and math.isfinite(raw_pos_msec)
                    and raw_pos_msec >= 0.0
                )
                strictly_increasing = (
                    pos_valid
                    and (prev_pos_msec is None or raw_pos_msec > prev_pos_msec)
                )

                if strictly_increasing:
                    timestamp = float(raw_pos_msec) / 1000.0
                    prev_pos_msec = float(raw_pos_msec)
                    self.stats.timestamp_source = "container_pos_msec"
                    self.stats.limitations = (
                        "OpenCV CAP_PROP_POS_MSEC may be synthesized from nominal FPS "
                        "on some codecs; VFR accuracy is not guaranteed unless verified."
                    )
                else:
                    if pos_valid and prev_pos_msec is not None:
                        self.stats.timestamp_anomaly_count += 1
                    if self.header_fps is not None:
                        timestamp = raw_frame_idx / self.header_fps
                        self.stats.timestamp_source = "header_fps_index"
                        self.stats.limitations = (
                            "Derived from container header FPS; variable-frame-rate "
                            "timing is not supported in fallback mode."
                        )
                    else:
                        self.stats.timestamp_source = "unreliable"
                        self.stats.timestamp_reliable = False
                        raise CameraError(
                            "unreliable_video_timestamps: container POS_MSEC is "
                            "missing/non-monotonic and header FPS is invalid."
                        )

                if (
                    raw_frame_idx >= 10
                    and (self.stats.timestamp_anomaly_count / (raw_frame_idx + 1)) > 0.05
                    and self.header_fps is None
                ):
                    self.stats.timestamp_source = "unreliable"
                    self.stats.timestamp_reliable = False
                    raise CameraError(
                        "unreliable_video_timestamps: excessive timestamp anomalies."
                    )

                raw_frame_idx += 1

                if timestamp >= self.duration_seconds:
                    logger.info(
                        "Offline video duration reached: %.2f seconds",
                        timestamp,
                    )
                    break

                if (
                    self.header_fps is not None
                    and self.header_fps > self.target_fps * 1.15
                    and last_yielded_ts is not None
                    and (timestamp - last_yielded_ts) < (self._min_frame_interval - 1e-6)
                ):
                    continue

                last_yielded_ts = timestamp

            # ----------------------------------------------------
            # Invalid frame
            # ----------------------------------------------------

            if not ret or frame_bgr is None:

                self.stats.total_frames += 1
                self.stats.invalid_frames += 1

                logger.warning(
                    "Frame %s could not be captured.",
                    index,
                )

                yield FrameResult(
                    index=index,
                    timestamp=timestamp,
                    rgb_frame=None,
                    valid=False,
                    error="capture_read_failed",
                )

                index += 1

                # A video file that reaches the end will continue
                # returning False. Stop instead of looping forever.
                if isinstance(self.source, str):
                    logger.info(
                        "Video file reached its end."
                    )
                    break

                # For webcams, back off briefly and fail fast if the device
                # persistently returns no frames (e.g. camera contention/disconnect).
                consecutive_read_failures += 1
                if (
                    (self.stats.total_frames == self.stats.invalid_frames and consecutive_read_failures >= 30)
                    or consecutive_read_failures >= 100
                ):
                    raise CameraError(
                        f"Webcam source '{self.source}' failed to capture frames "
                        f"({consecutive_read_failures} consecutive read failures)."
                    )
                time.sleep(0.02)
                continue

            consecutive_read_failures = 0

            # ----------------------------------------------------
            # Convert BGR -> RGB
            # ----------------------------------------------------

            try:

                rgb_frame = cv2.cvtColor(
                    frame_bgr,
                    cv2.COLOR_BGR2RGB,
                )

                height, width = frame_bgr.shape[:2]

            except Exception as exc:

                self.stats.total_frames += 1
                self.stats.invalid_frames += 1

                logger.warning(
                    "Frame conversion failed: %s",
                    exc,
                )

                yield FrameResult(
                    index=index,
                    timestamp=timestamp,
                    rgb_frame=None,
                    valid=False,
                    error="frame_conversion_failed",
                )

                index += 1

                continue

            # ----------------------------------------------------
            # Valid frame
            # ----------------------------------------------------

            self.stats.total_frames += 1

            yield FrameResult(
                index=index,
                timestamp=timestamp,
                rgb_frame=rgb_frame,
                width=width,
                height=height,
                valid=True,
            )

            index += 1

        logger.info(
            "Frame capture finished. "
            "total_frames=%s invalid_frames=%s",
            self.stats.total_frames,
            self.stats.invalid_frames,
        )