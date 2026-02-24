"""
Async Motor Node using the new AsyncNodeService base class.

Motor is the most complex node:
- 150Hz control loop with precise timing
- Writer runs as asyncio task (not thread)
- Preview still runs in separate process (OpenCV + avoid GIL)

Key changes from node_motor.py:
- main_loop is async, uses await asyncio.sleep() for timing
- Hardware I/O (command, get_state) runs in executor
- Writer uses asyncio.Queue instead of threading.Queue
"""
import asyncio
import json
import logging
import multiprocessing as mp
import os
import time
from collections import deque
from pathlib import Path
from queue import Full
from typing import Any, Dict, Optional

from motor_dm import DMMotorDriver
from zumi_core_async import AsyncNodeService
from zumi_config import (
    HTTP_CONF,
    MOTOR_CONF,
    NodeStatus,
    PREVIEW_CONF,
    STORAGE_CONF,
    get_default_gripper_id,
)

logger = logging.getLogger("MotorAsync")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
logger.addHandler(_handler)
logger.propagate = False


def _build_driver(auto_set_zero: bool = True) -> DMMotorDriver:
    return DMMotorDriver(
        serial_port=MOTOR_CONF.SERIAL_PORT,
        slave_id=MOTOR_CONF.SLAVE_ID,
        master_id=MOTOR_CONF.MASTER_ID,
        auto_set_zero=auto_set_zero,
    )


# ==========================================================================
# Preview Process (unchanged - runs in separate process for GIL isolation)
# ==========================================================================


class MotorPreviewProcess(mp.Process):
    """Real-time motor data visualization using OpenCV."""

    def __init__(self, data_queue: mp.Queue, gripper_id: str, stop_event: mp.Event):
        super().__init__(daemon=True)
        self.data_queue = data_queue
        self.gripper_id = gripper_id
        self.stop_event = stop_event

    def run(self):
        import cv2
        import numpy as np

        cv2.setNumThreads(1)

        width, height = 800, 600
        plot_height = height // 3
        margin_left, margin_right = 60, 20
        margin_top, margin_bottom = 25, 20
        plot_width = width - margin_left - margin_right

        buffer_size = PREVIEW_CONF.MOTOR_BUFFER_SIZE
        pos_buffer = deque(maxlen=buffer_size)
        vel_buffer = deque(maxlen=buffer_size)
        tau_buffer = deque(maxlen=buffer_size)

        ranges = [(-1.0, 1.0), (-5.0, 5.0), (-2.0, 2.0)]
        labels = ["Position (rad)", "Velocity (rad/s)", "Torque (Nm)"]
        colors = [(255, 100, 100), (100, 255, 100), (100, 100, 255)]

        window_name = f"Motor Preview: {self.gripper_id}"
        interval_ms = int(1000 / PREVIEW_CONF.MOTOR_PREVIEW_FPS)

        def draw_plot(canvas, data, y_range, color, y_offset, label):
            y_min, y_max = y_range
            plot_y_start = y_offset + margin_top
            plot_y_end = y_offset + plot_height - margin_bottom
            plot_h = plot_y_end - plot_y_start

            cv2.rectangle(
                canvas,
                (margin_left, plot_y_start),
                (margin_left + plot_width, plot_y_end),
                (40, 40, 40),
                -1,
            )
            cv2.rectangle(
                canvas,
                (margin_left, plot_y_start),
                (margin_left + plot_width, plot_y_end),
                (80, 80, 80),
                1,
            )

            zero_y = int(plot_y_start + plot_h * (y_max / (y_max - y_min)))
            if plot_y_start < zero_y < plot_y_end:
                cv2.line(
                    canvas,
                    (margin_left, zero_y),
                    (margin_left + plot_width, zero_y),
                    (60, 60, 60),
                    1,
                )

            cv2.putText(
                canvas,
                label,
                (5, y_offset + plot_height // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
            )

            for val in [y_min, 0, y_max]:
                y_pos = int(
                    plot_y_start + plot_h * (1 - (val - y_min) / (y_max - y_min))
                )
                if plot_y_start <= y_pos <= plot_y_end:
                    cv2.putText(
                        canvas,
                        f"{val:.1f}",
                        (margin_left - 35, y_pos + 4),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        (150, 150, 150),
                        1,
                    )

            n = len(data)
            if n >= 2:
                import numpy as np

                points = []
                for i, val in enumerate(data):
                    x = margin_left + int(i * plot_width / max(n - 1, 1))
                    y = plot_y_start + int(
                        plot_h * (1 - (val - y_min) / (y_max - y_min))
                    )
                    y = max(plot_y_start, min(plot_y_end, y))
                    points.append((x, y))
                cv2.polylines(
                    canvas,
                    [np.array(points, dtype=np.int32)],
                    False,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(window_name, 850, 50)

        while not self.stop_event.is_set():
            while True:
                try:
                    data = self.data_queue.get_nowait()
                    pos_buffer.append(data["pos"])
                    vel_buffer.append(data["vel"])
                    tau_buffer.append(data["tau"])
                except Exception:
                    break

            import numpy as np

            canvas = np.zeros((height, width, 3), dtype=np.uint8)
            cv2.putText(
                canvas,
                f"Motor: {self.gripper_id}",
                (width // 2 - 60, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )

            buffers = [pos_buffer, vel_buffer, tau_buffer]
            for i, (buf, rng, lbl, clr) in enumerate(
                zip(buffers, ranges, labels, colors)
            ):
                draw_plot(canvas, buf, rng, clr, i * plot_height, lbl)

            cv2.imshow(window_name, canvas)
            key = cv2.waitKey(interval_ms) & 0xFF
            if key == ord("q") or key == 27:
                self.stop_event.set()
                break

        try:
            cv2.destroyWindow(window_name)
        except Exception:
            pass


# ==========================================================================
# Async Writer Task
# ==========================================================================


class AsyncMotorWriter:
    """
    Async writer that handles all disk I/O for motor data.

    Uses asyncio.Queue instead of threading.Queue.
    Writes happen in executor to avoid blocking event loop.
    """

    def __init__(self):
        self._queue: asyncio.Queue = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None
        self._file: Optional[Any] = None
        self._path: Optional[Path] = None

    async def start(self):
        """Start the writer task."""
        self._task = asyncio.create_task(self._loop(), name="motor-writer")

    async def stop(self):
        """Stop the writer task."""
        await self._queue.put(None)  # Sentinel to signal exit
        if self._task and not self._task.done():
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.TimeoutError:
                self._task.cancel()
                try:
                    await self._task
                except asyncio.CancelledError:
                    pass

    async def put(self, msg_type: str, payload: Any):
        """Put a message on the queue."""
        await self._queue.put((msg_type, payload))

    async def _loop(self):
        """Main writer loop."""
        loop = asyncio.get_running_loop()

        while True:
            try:
                item = await self._queue.get()
            except Exception:
                break

            if item is None:  # Exit signal
                break

            try:
                msg_type, payload = item
            except (TypeError, ValueError):
                continue

            try:
                if msg_type == "START":
                    path = payload["path"]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    self._path = path
                    self._file = await loop.run_in_executor(
                        None, lambda: path.open("w")
                    )
                    logger.info(f"[Writer] Started: {path.name}")

                elif msg_type == "DATA":
                    if self._file:
                        # Batch write in executor
                        content = "".join(json.dumps(record) + "\n" for record in payload)
                        await loop.run_in_executor(None, self._file.write, content)
                        await loop.run_in_executor(None, self._file.flush)

                elif msg_type == "DISCARD":
                    logger.warning("[Writer] DISCARDING current recording")
                    if self._file:
                        await loop.run_in_executor(None, self._file.close)
                        self._file = None
                    path_to_remove = payload.get("path") if payload else self._path
                    if path_to_remove and path_to_remove.exists():
                        try:
                            path_to_remove.unlink()
                            logger.info(
                                f"[Writer] Removed partial file: {path_to_remove.name}"
                            )
                        except Exception:
                            pass
                    self._path = None

                elif msg_type == "STOP":
                    if self._file:
                        await loop.run_in_executor(None, self._file.close)
                        self._file = None
                        logger.info(f"[Writer] Saved: {self._path.name}")
                    self._path = None

            except Exception as exc:
                logger.error(f"[Writer] Error: {exc}")


# ==========================================================================
# Motor Node
# ==========================================================================


class MotorNodeAsync(AsyncNodeService):
    """
    Async motor node using state machine.

    Motor is the most complex node:
    - 150Hz control loop (must be precise)
    - Hardware I/O via executor
    - Writer as async task
    - Preview in separate process
    """

    RECOVERY_BACKOFF_BASE = 1.0
    RECOVERY_BACKOFF_MAX = 10.0

    # Use dedicated executor for motor I/O (single worker for serial port)
    EXECUTOR_WORKERS = 1
    EXECUTOR_TIMEOUT = 0.1  # 100ms timeout for motor commands

    def __init__(
        self,
        gripper_id: Optional[str] = None,
        port: Optional[int] = None,
        preview: bool = False,
    ):
        self.gripper_id = gripper_id or get_default_gripper_id()
        self.target_freq = MOTOR_CONF.TARGET_FREQ
        self.batch_size = max(10, int(self.target_freq * 0.25))  # ~250ms worth
        self.lock_duration = MOTOR_CONF.LOCK_DURATION

        # Driver (initialized in on_init)
        self.driver: Optional[DMMotorDriver] = None

        # Writer task
        self._writer: Optional[AsyncMotorWriter] = None

        # Recording state
        self.local_buffer: list = []
        self.recording_start_time: float = 0.0
        self.iter_idx: int = 0
        self.current_path: Optional[Path] = None

        # Preview (separate process)
        self.preview_enabled = preview
        self.preview_queue: Optional[mp.Queue] = None
        self.preview_process: Optional[MotorPreviewProcess] = None
        self.preview_stop_event: Optional[mp.Event] = None

        super().__init__(
            name=f"motor_{self.gripper_id}",
            host=HTTP_CONF.MOTOR_HOST,
            port=port or HTTP_CONF.MOTOR_PORT,
        )

    def _episode_path(self, run_id: str, episode: Optional[int]) -> Path:
        """Get path for motor data file."""
        ep_val = episode if episode is not None else 1
        ep_tag = f"ep{int(ep_val):03d}"
        run_dir = STORAGE_CONF.DATA_DIR / run_id
        return run_dir / f"{run_id}_{ep_tag}_{self.gripper_id}_motor.jsonl"

    # ==========================================================================
    # Preview management (separate process)
    # ==========================================================================

    def _start_preview(self):
        """Start the preview process."""
        if os.environ.get("DISPLAY") is None:
            logger.warning("[Preview] No display available, skipping preview")
            return

        self.preview_queue = mp.Queue(maxsize=PREVIEW_CONF.MOTOR_QUEUE_SIZE)
        self.preview_stop_event = mp.Event()
        self.preview_process = MotorPreviewProcess(
            self.preview_queue, self.gripper_id, self.preview_stop_event
        )
        self.preview_process.start()
        logger.info("[Preview] Motor preview process started")

    def _stop_preview(self):
        """Stop the preview process."""
        if self.preview_stop_event:
            self.preview_stop_event.set()
        if self.preview_process and self.preview_process.is_alive():
            self.preview_process.join(timeout=2.0)
            if self.preview_process.is_alive():
                self.preview_process.terminate()
        self.preview_process = None
        self.preview_queue = None
        self.preview_stop_event = None

    # ==========================================================================
    # AsyncNodeService implementation
    # ==========================================================================

    async def on_init(self):
        """Initialize motor driver."""
        # Build driver (blocking I/O)
        self.driver = await self._executor.run_blocking(
            _build_driver, auto_set_zero=True, timeout=10.0
        )

        # Start writer task
        self._writer = AsyncMotorWriter()
        await self._writer.start()

        # Start preview if enabled
        if self.preview_enabled:
            self._start_preview()

        logger.info(f"Motor node initialized (gripper_id={self.gripper_id})")

    async def main_loop(self):
        """
        Main motor control loop at 150Hz.

        Key design decisions:
        - Hardware I/O (command, get_state) runs in executor
        - Uses time.time() for timing (more precise than asyncio.sleep alone)
        - Drift correction to maintain consistent frequency
        """
        interval = 1.0 / self.target_freq
        get_time = time.time
        consecutive_failures = 0
        max_failures = 3
        stale_threshold = 0.1  # 100ms
        last_logged_stale_time = 0.0
        consecutive_stale = 0
        max_consecutive_stale = int(2.0 * self.target_freq)  # ~2s timeout
        preview_iter = 0
        next_wake = get_time()

        while self._is_running:
            loop_start = get_time()

            # Decide whether to lock gripper position
            should_lock = not self.is_recording or (
                get_time() - self.recording_start_time < self.lock_duration
            )

            # Send command (triggers CAN communication)
            try:
                if should_lock:
                    # Position lock: kp=0.8, kd=0.05
                    await self._executor.run_blocking(
                        self.driver.command,
                        0.0, 0.0, 0.0, 0.8, 0.05,
                        timeout=self.EXECUTOR_TIMEOUT,
                    )
                else:
                    # Zero torque: free movement
                    await self._executor.run_blocking(
                        self.driver.command,
                        0.0, 0.0, 0.0, 0.0, 0.0,
                        timeout=self.EXECUTOR_TIMEOUT,
                    )
                consecutive_failures = 0
            except asyncio.TimeoutError:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    logger.warning(
                        f"Motor command timeout ({consecutive_failures}/{max_failures})"
                    )
                if consecutive_failures >= max_failures:
                    raise RuntimeError(
                        f"Motor communication lost after {consecutive_failures} timeouts"
                    )
                # Continue to next iteration
                next_wake += interval
                await self._precise_sleep(next_wake - get_time())
                continue
            except Exception as exc:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    logger.warning(
                        f"Motor command failed ({consecutive_failures}/{max_failures}): {exc}"
                    )
                if consecutive_failures >= max_failures:
                    raise RuntimeError(
                        f"Motor communication lost: {exc}"
                    ) from exc
                next_wake += interval
                await self._precise_sleep(next_wake - get_time())
                continue

            # Read state if recording OR preview is active
            should_read_state = self.is_recording or self.preview_queue is not None
            if should_read_state:
                try:
                    state = await self._executor.run_blocking(
                        self.driver.get_state,
                        timeout=self.EXECUTOR_TIMEOUT,
                    )
                    now = get_time()
                    data_age = now - state.last_update_time

                    # Handle stale data (only during recording)
                    if self.is_recording and data_age > stale_threshold:
                        consecutive_stale += 1
                        if now - last_logged_stale_time > 1.0:
                            logger.warning(
                                f"[Record] Motor data stale! Age: {data_age:.3f}s "
                                f"({consecutive_stale}/{max_consecutive_stale})"
                            )
                            last_logged_stale_time = now
                        if consecutive_stale >= max_consecutive_stale:
                            raise RuntimeError(
                                f"Stale data too long: {consecutive_stale} consecutive"
                            )
                        # Skip to next iteration
                        next_wake += interval
                        await self._precise_sleep(next_wake - get_time())
                        continue

                    consecutive_stale = 0

                    # Send to preview (decimated, non-blocking)
                    if self.preview_queue is not None:
                        preview_iter += 1
                        if preview_iter % PREVIEW_CONF.MOTOR_DECIMATION == 0:
                            try:
                                self.preview_queue.put_nowait({
                                    "ts": now,
                                    "pos": state.position,
                                    "vel": state.velocity,
                                    "tau": state.torque,
                                })
                            except Full:
                                pass  # Drop frame, don't block

                    # Record data
                    if self.is_recording:
                        record = {
                            "ts": now,
                            "pos": [state.position],
                            "vel": [state.velocity],
                            "tau": [state.torque],
                            "iter": self.iter_idx,
                        }
                        self.local_buffer.append(record)
                        self.iter_idx += 1

                        # Batch send to writer
                        if len(self.local_buffer) >= self.batch_size:
                            await self._writer.put("DATA", self.local_buffer)
                            self.local_buffer = []

                except asyncio.TimeoutError:
                    logger.warning("State read timeout")
                except Exception as exc:
                    logger.error(f"State read failed: {exc}")

            # Precise timing with drift correction
            next_wake += interval
            await self._precise_sleep(next_wake - get_time())

    async def _precise_sleep(self, duration: float):
        """
        Precise sleep with spin-wait for sub-millisecond accuracy.

        For durations > 2ms, uses asyncio.sleep for most of it.
        Final spin-wait ensures precise wake time.
        """
        if duration <= 0:
            return

        slack = 0.002  # 2ms slack for spin-wait
        if duration > slack:
            await asyncio.sleep(duration - slack)

        # Spin-wait for final precision
        target = time.time() + max(0, duration - (duration if duration <= slack else slack))
        while time.time() < target:
            pass

    async def on_prepare(self, run_id: Optional[str], episode: Optional[int]) -> bool:
        """Prepare for recording."""
        max_retries = 3
        retry_delay = 0.5

        for attempt in range(max_retries):
            try:
                # Send command to ensure CAN communication is working
                await self._executor.run_blocking(
                    self.driver.command, 0, 0, 0, 0, 0, timeout=self.EXECUTOR_TIMEOUT
                )
                state = await self._executor.run_blocking(
                    self.driver.get_state, timeout=self.EXECUTOR_TIMEOUT
                )

                # Check gripper position
                if state.position >= 0.1:
                    logger.warning(
                        f"Gripper position ({state.position:.3f}) >= 0.1, "
                        "starting with gripper open"
                    )

                # Set zero position
                await self._executor.run_blocking(
                    self.driver.set_zero, timeout=self.EXECUTOR_TIMEOUT
                )
                logger.info("Gripper zero position set.")
                return True

            except Exception as exc:
                if attempt < max_retries - 1:
                    logger.warning(
                        f"Prepare attempt {attempt + 1}/{max_retries} failed: {exc}, retrying..."
                    )
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"Prepare failed after {max_retries} attempts: {exc}")
                    return False
        return False

    async def on_start_recording(self, run_id: str, episode: int):
        """Start motor recording."""
        # Re-zero immediately before recording
        await self._executor.run_blocking(
            self.driver.set_zero, timeout=self.EXECUTOR_TIMEOUT
        )

        path = self._episode_path(run_id, episode)
        self.current_path = path
        self.recording_start_time = time.time()
        self.iter_idx = 0
        self.local_buffer = []

        # Tell writer to start new file
        await self._writer.put("START", {"path": path})
        logger.info(f"[Record] START motor -> {path.name}")

    async def on_stop_recording(self):
        """Stop motor recording."""
        logger.info(f"[Record] STOP motor, buffer_size={len(self.local_buffer)}")

        # Flush remaining buffer
        if self.local_buffer:
            await self._writer.put("DATA", self.local_buffer)
            self.local_buffer = []

        # Tell writer to close file
        await self._writer.put("STOP", None)
        self.current_path = None

    def check_hardware_health_sync(self):
        """Check motor communication (sync, runs in executor)."""
        self.driver.command(0.0, 0.0, 0.0, 0.0, 0.0)

    async def on_discard_run(self, run_id: Optional[str], episode: Optional[int]):
        """Discard motor recording."""
        path = self._episode_path(run_id, episode)

        # Clear buffer
        self.local_buffer = []

        # Tell writer to discard
        if self._writer:
            await self._writer.put("DISCARD", {"path": path})

        self.current_path = None

    async def on_shutdown(self):
        """Cleanup on shutdown."""
        self._stop_preview()

        if self._writer:
            await self._writer.stop()

        if self.driver:
            try:
                await self._executor.run_blocking(
                    self.driver.shutdown, timeout=5.0
                )
            except Exception:
                pass

        logger.info("Motor node shutdown.")

    async def can_recover(self, exc: Exception) -> bool:
        """Only recover from communication-related errors."""
        return isinstance(exc, (TimeoutError, RuntimeError, OSError, asyncio.TimeoutError))

    async def _cleanup_for_recovery(self):
        """Clean up before recovery attempt."""
        # Clear buffer
        self.local_buffer = []

        # Discard current file if any
        if self.current_path and self._writer:
            await self._writer.put("DISCARD", {"path": self.current_path})

        self.current_path = None

        # Shutdown old driver
        if self.driver:
            try:
                await self._executor.run_blocking(
                    self.driver.shutdown, timeout=5.0
                )
            except Exception:
                pass
            self.driver = None

    async def on_recover(self):
        """Reinitialize driver after recovery."""
        self.driver = await self._executor.run_blocking(
            _build_driver, auto_set_zero=False, timeout=10.0
        )
        # Verify communication
        await self._executor.run_blocking(
            self.driver.command, 0.0, 0.0, 0.0, 0.8, 0.05, timeout=self.EXECUTOR_TIMEOUT
        )
        logger.info("Motor driver recovered.")

    async def after_recover(self):
        """Reset recording state after recovery."""
        self.iter_idx = 0
        self.local_buffer = []
        self.current_path = None

    def extra_status(self) -> Dict[str, Any]:
        return {
            "motor_file": str(self.current_path) if self.current_path else None,
        }


# ==========================================================================
# Validation (unchanged from original)
# ==========================================================================


def validate(run_id: str, episode: Optional[int], gripper_id: Optional[str] = None):
    from validator import ValidationResult

    gripper_id = gripper_id or get_default_gripper_id()
    ep_val = episode if episode is not None else 1
    ep_tag = f"ep{int(ep_val):03d}"
    run_dir = STORAGE_CONF.DATA_DIR / run_id

    candidates = sorted(run_dir.glob(f"{run_id}_{ep_tag}_{gripper_id}*_motor.jsonl"))

    if not candidates:
        return ValidationResult(
            False,
            "motor_missing",
            f"Motor data missing: {run_id}_{ep_tag}_{gripper_id}_motor.jsonl",
        )

    path = candidates[0]

    if path.stat().st_size < 10:
        return ValidationResult(False, "motor_empty", "Motor data empty")

    try:
        count = 0
        first_ts = None
        last_ts = None
        all_positions = []

        with path.open() as fh:
            for line in fh:
                record = json.loads(line)
                ts = float(record.get("ts"))
                pos = record.get("pos", [])

                if first_ts is None:
                    first_ts = ts
                last_ts = ts

                if pos:
                    all_positions.append(float(pos[0]))
                count += 1

        if count == 0:
            return ValidationResult(False, "motor_empty", "Motor data empty")

        # Check sample rate
        if first_ts and last_ts and last_ts > first_ts:
            duration = last_ts - first_ts
            expected_samples = duration * MOTOR_CONF.TARGET_FREQ
            sample_ratio = count / expected_samples if expected_samples > 0 else 0

            if sample_ratio < 0.5 and count > 10:
                return ValidationResult(
                    False,
                    "motor_sample_rate_low",
                    f"Sample rate too low: {count} samples in {duration:.1f}s "
                    f"(expected ~{int(expected_samples)}, ratio={sample_ratio:.1%})",
                )

        # Check if data is flat
        if all_positions:
            unique_positions = len(set(round(p, 6) for p in all_positions))
            if unique_positions < 5:
                return ValidationResult(
                    False,
                    "motor_flat",
                    f"Motor data not changing (only {unique_positions} unique values)",
                )

        # Check start position
        if all_positions:
            mean_start = sum(all_positions[:10]) / min(len(all_positions), 10)
            if abs(mean_start) > 0.1:
                return ValidationResult(
                    False,
                    "motor_start_nonzero",
                    f"Start pos not zero: {mean_start:.3f}",
                )

        # Check timestamps
        if first_ts and last_ts and last_ts <= first_ts:
            return ValidationResult(
                False, "motor_invalid_ts", "Motor timestamps not increasing"
            )

    except Exception as exc:
        return ValidationResult(False, "motor_corrupt", f"Motor data invalid: {exc}")

    return ValidationResult(True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper-id", default=None, help="Gripper ID (e.g., gp00)")
    parser.add_argument("--port", type=int, default=HTTP_CONF.MOTOR_PORT, help="HTTP port")
    parser.add_argument("--preview", action="store_true", help="Enable real-time preview")
    args = parser.parse_args()

    node = MotorNodeAsync(
        gripper_id=args.gripper_id,
        port=args.port,
        preview=args.preview,
    )
    node.start()
