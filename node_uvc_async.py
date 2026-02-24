"""
Async UVC Node using the new AsyncNodeService base class.

UVC camera has moderate complexity:
- main_loop just sleeps (camera runs in separate process)
- Recording controlled via UvcCamera/VideoRecorder
- Sidecar writer runs in asyncio task
"""
import asyncio
import json
import logging
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
from multiprocessing.managers import SharedMemoryManager

from umi.real_world.uvc_camera import UvcCamera
from umi.real_world.video_recorder import VideoRecorder
from zumi_core_async import AsyncNodeService
from zumi_config import (
    HTTP_CONF,
    NodeStatus,
    PREVIEW_CONF,
    STORAGE_CONF,
    UVC_CONF,
    get_default_gripper_id,
)

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logger = logging.getLogger("UvcAsync")


# ==========================================================================
# Backend Selection (same as original)
# ==========================================================================


def _is_pi() -> bool:
    try:
        model = Path("/proc/device-tree/model").read_text().lower()
        return "raspberry" in model
    except Exception:
        return False


def _has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def _build_video_recorder(fps: int) -> VideoRecorder:
    """Select a recorder based on platform."""
    if _has_nvidia():
        logger.info("Using NVENC (hevc_nvenc) backend.")
        return VideoRecorder(
            fps=fps,
            codec="hevc_nvenc",
            input_pix_fmt="bgr24",
            bit_rate=8_000_000,
            pix_fmt="yuv420p",
        )

    if _is_pi():
        logger.info("Using V4L2M2M (h264_v4l2m2m) backend.")
        return VideoRecorder(
            fps=fps,
            codec="h264_v4l2m2m",
            input_pix_fmt="bgr24",
            bit_rate=6_000_000,
            pix_fmt="yuv420p",
        )

    logger.info("Using software H.264 backend.")
    return VideoRecorder(
        fps=fps,
        codec="h264",
        input_pix_fmt="bgr24",
        bit_rate=6_000_000,
        pix_fmt="yuv420p",
    )


# ==========================================================================
# Sidecar Writer (async version)
# ==========================================================================


class AsyncSidecarWriter:
    """
    Async sidecar writer that logs frame timestamps.

    Runs as an asyncio task instead of a thread.
    """

    def __init__(self, path: Path, ring_buffer: Any):
        self.path = path
        self.ring_buffer = ring_buffer
        self._task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()
        self._last_count = 0

    async def start(self):
        """Start the sidecar writer task."""
        self._stop_event.clear()
        self._last_count = self.ring_buffer.count
        self._task = asyncio.create_task(self._loop(), name="sidecar-writer")

    async def stop(self):
        """Stop the sidecar writer task."""
        self._stop_event.set()
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

    async def _loop(self):
        """Main sidecar loop."""
        self.path.parent.mkdir(parents=True, exist_ok=True)

        # Open file in executor (blocking I/O)
        loop = asyncio.get_running_loop()
        fh = await loop.run_in_executor(None, lambda: self.path.open("w"))

        try:
            while not self._stop_event.is_set():
                try:
                    current_count = self.ring_buffer.count
                    new_frames = current_count - self._last_count

                    if new_frames <= 0:
                        await asyncio.sleep(0.01)
                        continue

                    # Check if falling behind
                    max_k = self.ring_buffer.get_max_k
                    if new_frames > max_k:
                        logger.warning(
                            f"[Sidecar] Falling behind: {new_frames} new frames, "
                            f"can only read {max_k}. Dropping {new_frames - max_k} frames."
                        )
                        new_frames = max_k

                    batch = self.ring_buffer.get_last_k(new_frames)
                    n = len(batch["timestamp"])

                    # Write records
                    lines = []
                    for i in range(n):
                        record = {
                            "frame_idx": int(batch.get("step_idx", [i])[i]),
                            "timestamp": float(batch["timestamp"][i]),
                            "capture_timestamp": float(
                                batch.get(
                                    "camera_capture_timestamp", batch["timestamp"]
                                )[i]
                            ),
                            "receive_timestamp": float(
                                batch.get(
                                    "camera_receive_timestamp", batch["timestamp"]
                                )[i]
                            ),
                        }
                        lines.append(json.dumps(record) + "\n")

                    # Write to file in executor (blocking I/O)
                    content = "".join(lines)
                    await loop.run_in_executor(None, fh.write, content)

                    self._last_count = current_count

                except Exception as exc:
                    logger.error(f"[Sidecar] ring buffer error: {exc}")
                    await asyncio.sleep(0.05)

        finally:
            await loop.run_in_executor(None, fh.flush)
            await loop.run_in_executor(None, fh.close)


# ==========================================================================
# Preview Thread (kept as thread for OpenCV compatibility)
# ==========================================================================


class UvcPreviewThread:
    """
    UVC preview using OpenCV.

    Kept as a thread because OpenCV GUI must run in main thread on some platforms.
    Managed via asyncio for start/stop.
    """

    def __init__(self, camera: UvcCamera, gripper_id: str, fps: int = 30):
        self.camera = camera
        self.gripper_id = gripper_id
        self.fps = fps
        self._stop_event = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self.window_name = f"UVC Preview: {gripper_id}"

    async def start(self):
        """Start the preview task."""
        if os.environ.get("DISPLAY") is None:
            logger.warning("[Preview] No display available, skipping preview")
            return

        self._stop_event.clear()
        self._task = asyncio.create_task(self._loop(), name="uvc-preview")

    async def stop(self):
        """Stop the preview task."""
        self._stop_event.set()
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, timeout=2.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

    async def _loop(self):
        """Preview loop running in asyncio."""
        cv2.setNumThreads(1)
        vis_data = None
        interval = 1.0 / self.fps

        # Create window
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            None, lambda: cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        )
        await loop.run_in_executor(None, lambda: cv2.moveWindow(self.window_name, 50, 50))

        try:
            while not self._stop_event.is_set():
                try:
                    if not self.camera.is_alive():
                        logger.warning("[Preview] Camera process died, stopping preview")
                        break

                    vis_data = self.camera.get_vis(out=vis_data)
                    frame = vis_data.get("color")
                    if frame is None:
                        await asyncio.sleep(0.1)
                        continue

                    if len(frame.shape) == 4:
                        frame = frame[0]

                    # Display (must be in executor for thread safety)
                    def show_frame():
                        cv2.imshow(self.window_name, frame[:, :, ::-1])
                        return cv2.waitKey(1) & 0xFF

                    key = await loop.run_in_executor(None, show_frame)
                    if key == ord("q") or key == 27:
                        break

                    await asyncio.sleep(interval)

                except Exception as exc:
                    logger.warning(f"[Preview] Frame error: {exc}")
                    await asyncio.sleep(0.1)

        finally:
            await loop.run_in_executor(
                None, lambda: cv2.destroyWindow(self.window_name)
            )


# ==========================================================================
# UVC Node
# ==========================================================================


class UvcNodeAsync(AsyncNodeService):
    """
    Async UVC node using state machine.

    UVC camera complexity is moderate:
    - Camera runs in separate multiprocessing Process (UvcCamera)
    - VideoRecorder handles encoding
    - Sidecar writer logs timestamps
    - This node just coordinates via state machine
    """

    AUTO_RECOVERY_ENABLED = True
    RECOVERY_BACKOFF_BASE = 2.0
    RECOVERY_BACKOFF_MAX = 30.0

    def __init__(
        self,
        gripper_id: Optional[str] = None,
        port: Optional[int] = None,
        preview: bool = False,
    ):
        self.gripper_id = gripper_id or get_default_gripper_id()
        self.preview_enabled = preview

        # Camera components (initialized in on_init)
        self.shm_manager: Optional[SharedMemoryManager] = None
        self.camera: Optional[UvcCamera] = None

        # Recording state
        self.current_video: Optional[Path] = None
        self.current_meta: Optional[Path] = None
        self._sidecar: Optional[AsyncSidecarWriter] = None

        # Preview
        self._preview: Optional[UvcPreviewThread] = None

        super().__init__(
            name=f"uvc_{self.gripper_id}",
            host=HTTP_CONF.UVC_HOST,
            port=port or HTTP_CONF.UVC_PORT,
        )

    def _build_camera(self) -> UvcCamera:
        """Build UvcCamera instance."""
        recorder = _build_video_recorder(UVC_CONF.FPS)

        def meta_transform(data):
            return {
                "camera_receive_timestamp": data["camera_receive_timestamp"],
                "camera_capture_timestamp": data["camera_capture_timestamp"],
                "timestamp": data.get("timestamp", 0.0),
                "step_idx": data.get("step_idx", 0),
            }

        return UvcCamera(
            shm_manager=self.shm_manager,
            dev_video_path=UVC_CONF.DEVICE,
            resolution=tuple(UVC_CONF.RESOLUTION),
            capture_fps=UVC_CONF.FPS,
            exposure=UVC_CONF.EXPOSURE,
            fourcc=UVC_CONF.FOURCC,
            cap_buffer_size=UVC_CONF.CAP_BUFFER_SIZE,
            put_fps=UVC_CONF.FPS,
            put_downsample=UVC_CONF.PUT_RATE_REGULATE,
            recording_transform=None,
            transform=meta_transform,
            video_recorder=recorder,
            verbose=False,
        )

    def _episode_paths(self, run_id: str, episode: Optional[int]) -> Tuple[Path, Path]:
        """Get paths for video and metadata files."""
        ep_val = episode if episode is not None else 1
        ep_tag = f"ep{int(ep_val):03d}"
        run_dir = STORAGE_CONF.DATA_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        video_path = run_dir / f"{run_id}_{ep_tag}_{self.gripper_id}_uvc.MP4"
        meta_path = run_dir / f"{run_id}_{ep_tag}_{self.gripper_id}_uvc.jsonl"
        return video_path, meta_path

    # ==========================================================================
    # AsyncNodeService implementation
    # ==========================================================================

    async def on_init(self):
        """Initialize UVC camera."""
        # Initialize shared memory manager
        self.shm_manager = SharedMemoryManager()
        await self._executor.run_blocking(self.shm_manager.start, timeout=10.0)

        # Build and start camera
        self.camera = self._build_camera()
        await self._executor.run_blocking(
            self.camera.start, wait=True, timeout=10.0
        )

        logger.info("UVC camera started.")

        # Start preview if enabled
        if self.preview_enabled:
            self._preview = UvcPreviewThread(
                camera=self.camera,
                gripper_id=self.gripper_id,
                fps=PREVIEW_CONF.UVC_PREVIEW_FPS,
            )
            await self._preview.start()

    async def main_loop(self):
        """
        UVC main loop - just sleep.

        Camera runs in separate process; recording is controlled via
        start_recording/stop_recording.
        """
        while self._is_running:
            await asyncio.sleep(0.1)

    async def on_prepare(self, run_id: Optional[str], episode: Optional[int]) -> bool:
        """Prepare for recording."""
        if not self.camera or not self.camera.is_alive():
            logger.error("Camera process not running.")
            return False

        # Check VideoRecorder health
        if self.camera.video_recorder and not self.camera.video_recorder.is_alive():
            logger.error("VideoRecorder process not running.")
            return False

        # Wait for camera to be ready
        for _ in range(20):
            if self.camera.is_ready:
                break
            await asyncio.sleep(0.05)
        if not self.camera.is_ready:
            logger.error("Camera not ready yet.")
            return False

        # Prepare VideoRecorder
        if self.camera.video_recorder:
            try:
                await self._executor.run_blocking(
                    self.camera.video_recorder.prepare_recording, timeout=5.0
                )
            except Exception as exc:
                logger.error(f"Prepare recording failed: {exc}")
                return False

        # Pre-create directories
        video_path, meta_path = self._episode_paths(run_id, episode)
        try:
            video_path.parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            logger.error(f"Prepare failed to create directory: {exc}")
            return False

        return True

    async def on_start_recording(self, run_id: str, episode: int):
        """Start UVC recording."""
        # Check VideoRecorder health
        if self.camera and self.camera.video_recorder:
            vr = self.camera.video_recorder
            if not vr.is_alive():
                logger.error("[Record] VideoRecorder process died! Cannot start.")
                raise RuntimeError("VideoRecorder process died")

            # Wait for VideoRecorder to be ready
            for _ in range(30):
                if vr.is_ready() and not vr.is_recording():
                    break
                await asyncio.sleep(0.1)
            else:
                logger.warning("[Record] VideoRecorder not ready, proceeding anyway")

        video_path, meta_path = self._episode_paths(run_id, episode)
        self.current_video = video_path
        self.current_meta = meta_path

        logger.info(f"[Record] START {video_path.name}")

        # Clear ring buffer and start sidecar
        try:
            self.camera.ring_buffer.clear()
        except Exception:
            pass

        self._sidecar = AsyncSidecarWriter(
            path=meta_path, ring_buffer=self.camera.ring_buffer
        )
        await self._sidecar.start()

        # Start camera recording
        await self._executor.run_blocking(
            self.camera.start_recording, str(video_path), start_time=-1, timeout=5.0
        )

    async def on_stop_recording(self):
        """Stop UVC recording."""
        logger.info("[Record] STOP requested.")

        try:
            await self._executor.run_blocking(
                self.camera.stop_recording, timeout=5.0
            )

            # Wait for VideoRecorder to reach idle state
            if self.camera and self.camera.video_recorder:
                for _ in range(30):
                    if self.camera.video_recorder.wait_idle(timeout=0.1):
                        break
                    await asyncio.sleep(0.1)
                else:
                    logger.warning("[Record] VideoRecorder did not reach idle state")

        finally:
            # Stop sidecar
            if self._sidecar:
                await self._sidecar.stop()
                self._sidecar = None

            self.current_video = None
            self.current_meta = None

            # Reinitialize camera to prevent SIGSEGV from shared memory corruption
            await self._reinitialize_camera()

    async def _reinitialize_camera(self):
        """
        Fully reinitialize camera system.

        Clears all shared memory state to prevent corruption across recording cycles.
        """
        logger.info("[Reinit] Stopping camera system...")

        # Stop preview
        if self._preview:
            await self._preview.stop()
            self._preview = None

        # Stop sidecar
        if self._sidecar:
            await self._sidecar.stop()
            self._sidecar = None

        # Stop camera process
        if self.camera:
            try:
                if self.camera.video_recorder and self.camera.video_recorder.is_recording():
                    await self._executor.run_blocking(
                        self.camera.stop_recording, timeout=3.0
                    )

                await self._executor.run_blocking(
                    self.camera.stop, wait=False, timeout=3.0
                )

                if self.camera.is_alive():
                    self.camera.join(timeout=3.0)
                    if self.camera.is_alive():
                        logger.warning(
                            "[Reinit] Camera process didn't exit cleanly, terminating..."
                        )
                        self.camera.terminate()
                        self.camera.join(timeout=1.0)
            except Exception as exc:
                logger.warning(f"[Reinit] Camera stop warning: {exc}")

        # Shutdown old SharedMemoryManager
        if self.shm_manager:
            try:
                self.shm_manager.shutdown()
            except Exception:
                pass

        # Create fresh SharedMemoryManager
        self.shm_manager = SharedMemoryManager()
        await self._executor.run_blocking(self.shm_manager.start, timeout=10.0)

        # Create fresh camera
        self.camera = self._build_camera()
        await self._executor.run_blocking(
            self.camera.start, wait=True, timeout=10.0
        )

        logger.info("[Reinit] Camera system reinitialized")

        # Reset state
        self.current_video = None
        self.current_meta = None

        # Restart preview if enabled
        if self.preview_enabled:
            self._preview = UvcPreviewThread(
                camera=self.camera,
                gripper_id=self.gripper_id,
                fps=PREVIEW_CONF.UVC_PREVIEW_FPS,
            )
            await self._preview.start()

    def check_hardware_health_sync(self):
        """Check camera health (sync, runs in executor)."""
        if not self.camera or not self.camera.is_alive():
            raise RuntimeError("Camera process stopped.")
        if not self.camera.is_ready:
            raise RuntimeError("Camera not ready.")
        if self.camera.video_recorder and not self.camera.video_recorder.is_alive():
            raise RuntimeError("VideoRecorder process stopped.")

    async def on_discard_run(self, run_id: Optional[str], episode: Optional[int]):
        """Discard UVC recording."""
        if self.state == "RECORDING":
            try:
                await self._executor.run_blocking(
                    self.camera.stop_recording, timeout=3.0
                )
            except Exception:
                pass

            if self._sidecar:
                await self._sidecar.stop()
                self._sidecar = None

        # Delete episode files
        ep_tag = f"ep{int(episode):03d}" if episode is not None else None
        patterns = []
        if ep_tag:
            patterns = [
                f"{run_id}_{ep_tag}_{self.gripper_id}_uvc.MP4",
                f"{run_id}_{ep_tag}_{self.gripper_id}_uvc.jsonl",
            ]
        else:
            patterns = [
                f"{run_id}_*_{self.gripper_id}_uvc.MP4",
                f"{run_id}_*_{self.gripper_id}_uvc.jsonl",
            ]

        run_dir = STORAGE_CONF.DATA_DIR / run_id
        for pattern in patterns:
            for path in run_dir.glob(pattern):
                try:
                    path.unlink()
                    logger.info(f"[Discard] Removed {path}")
                except FileNotFoundError:
                    continue
                except Exception as exc:
                    logger.error(f"[Discard] Failed to delete {path}: {exc}")

        # Reinitialize camera
        await self._reinitialize_camera()

    async def on_shutdown(self):
        """Cleanup on shutdown."""
        # Stop preview
        if self._preview:
            await self._preview.stop()
            self._preview = None

        # Stop sidecar
        if self._sidecar:
            await self._sidecar.stop()
            self._sidecar = None

        # Stop camera
        if self.camera:
            try:
                await self._executor.run_blocking(
                    self.camera.stop, wait=True, timeout=5.0
                )
            except Exception as exc:
                logger.error(f"Camera stop failed: {exc}")

        # Shutdown shared memory
        if self.shm_manager:
            try:
                self.shm_manager.shutdown()
            except Exception:
                pass

        logger.info("UVC node shutdown.")

    async def can_recover(self, exc: Exception) -> bool:
        """Determine if recovery should be attempted."""
        recoverable_types = (RuntimeError, OSError, TimeoutError)
        return isinstance(exc, recoverable_types)

    async def _cleanup_for_recovery(self):
        """Pre-recovery cleanup."""
        logger.info("[Recovery] Cleaning up old resources...")

        if self._sidecar:
            await self._sidecar.stop()
            self._sidecar = None

        if self.camera:
            try:
                if self.camera.video_recorder and self.camera.video_recorder.is_recording():
                    await self._executor.run_blocking(
                        self.camera.stop_recording, timeout=3.0
                    )
                await self._executor.run_blocking(
                    self.camera.stop, wait=False, timeout=3.0
                )
            except Exception as exc:
                logger.warning(f"[Recovery] Camera cleanup warning: {exc}")

    async def on_recover(self):
        """Reinitialize camera system."""
        logger.info("[Recovery] Reinitializing camera system...")
        await self._reinitialize_camera()
        logger.info("[Recovery] Camera system reinitialized successfully")

    async def after_recover(self):
        """Post-recovery state reset."""
        pass

    def extra_status(self) -> Dict[str, Any]:
        return {
            "video_path": str(self.current_video) if self.current_video else None,
        }


# ==========================================================================
# Validation (unchanged from original)
# ==========================================================================


def validate(run_id: str, episode: int, gripper_id: Optional[str] = None):
    """Basic UVC validator."""
    from validator import ValidationResult, check_video_decoding, get_video_duration

    gripper_id = gripper_id or get_default_gripper_id()
    ep_tag = f"ep{int(episode):03d}"
    run_dir = STORAGE_CONF.DATA_DIR / run_id
    video_path = run_dir / f"{run_id}_{ep_tag}_{gripper_id}_uvc.MP4"
    sidecar_path = run_dir / f"{run_id}_{ep_tag}_{gripper_id}_uvc.jsonl"

    if not video_path.exists():
        return ValidationResult(False, "video_missing", f"UVC video missing: {video_path.name}")
    if not sidecar_path.exists():
        return ValidationResult(False, "meta_missing", f"UVC sidecar missing: {sidecar_path.name}")

    if not check_video_decoding(video_path):
        return ValidationResult(False, "video_corrupt", "UVC video decode failed")

    duration = get_video_duration(video_path)
    if duration is None or duration <= 0:
        return ValidationResult(False, "video_invalid", "Cannot read UVC video duration")

    try:
        with sidecar_path.open() as fh:
            timestamps = [json.loads(line).get("timestamp") for line in fh]
    except Exception as exc:
        return ValidationResult(False, "meta_corrupt", f"UVC sidecar invalid: {exc}")

    timestamps = [t for t in timestamps if t is not None]
    if not timestamps:
        return ValidationResult(False, "meta_empty", "UVC sidecar empty")

    ts_span = max(timestamps) - min(timestamps)
    if abs(ts_span - duration) > 1.0:
        return ValidationResult(
            False, "sync_error", f"Video duration {duration:.2f}s vs meta span {ts_span:.2f}s"
        )

    return ValidationResult(True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper-id", default=None, help="Gripper ID (e.g., gp00)")
    parser.add_argument("--port", type=int, default=HTTP_CONF.UVC_PORT, help="HTTP port")
    parser.add_argument("--preview", action="store_true", help="Enable real-time preview")
    args = parser.parse_args()

    node = UvcNodeAsync(
        gripper_id=args.gripper_id,
        port=args.port,
        preview=args.preview,
    )
    node.start()
