"""
Stateless Motor Node (V2 Architecture).

Key differences from node_motor.py (V1):
- No recording state - always publishing data
- Recorder handles file writing
- Zeroconf service registration
- ZMQ PUB for data (msgpack serialized)
"""
import logging
import multiprocessing as mp
import os
import time
from collections import deque
from queue import Full
from typing import Optional

from motor_dm import DMMotorDriver
from sensor_base import StatelessSensorNode
from zumi_config import (
    HTTP_CONF,
    MOTOR_CONF,
    PREVIEW_CONF,
    ZEROCONF_CONF,
    ZMQ_DATA_CONF,
    get_default_gripper_id,
)
from zumi_util import RateLimiter

logger = logging.getLogger("MotorV2")
logger.setLevel(logging.INFO)
_handler = logging.StreamHandler()
_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(message)s"))
logger.addHandler(_handler)
logger.propagate = False


def _build_driver(serial_port: str = None, auto_set_zero: bool = True) -> DMMotorDriver:
    return DMMotorDriver(
        serial_port=serial_port or MOTOR_CONF.SERIAL_PORT,
        slave_id=MOTOR_CONF.SLAVE_ID,
        master_id=MOTOR_CONF.MASTER_ID,
        auto_set_zero=auto_set_zero,
    )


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

        from queue import Empty

        while not self.stop_event.is_set():
            # Drain queue
            while True:
                try:
                    data = self.data_queue.get_nowait()
                    pos_buffer.append(data["pos"])
                    vel_buffer.append(data["vel"])
                    tau_buffer.append(data["tau"])
                except Empty:
                    break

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

        cv2.destroyWindow(window_name)


class MotorNodeV2(StatelessSensorNode):
    """
    Stateless motor node that always publishes motor state.

    The node:
    - Initializes motor driver on startup
    - Runs main loop at TARGET_FREQ (150Hz)
    - Always sends command() to maintain CAN communication
    - Always publishes motor state via ZMQ
    - Does NOT manage recording state (Recorder handles that)

    Fail-fast: any error crashes the process, external supervisor restarts.
    """

    # Disable auto-recovery - let external supervisor (rapid_driver) handle restarts
    AUTO_RECOVERY_ENABLED = False

    def __init__(
        self,
        gripper_id: str = None,
        port: int = None,
        preview: bool = False,
        device: str = None,
    ):
        self.gripper_id = gripper_id or get_default_gripper_id()
        self.device = device  # Serial port path (e.g., /dev/motor)
        self.driver: Optional[DMMotorDriver] = None
        self.target_freq = MOTOR_CONF.TARGET_FREQ

        # Preview state
        self.preview_enabled = preview
        self.preview_queue: Optional[mp.Queue] = None
        self.preview_process: Optional[MotorPreviewProcess] = None
        self.preview_stop_event: Optional[mp.Event] = None

        # Sequence number for detecting message loss
        self._seq = 0

        super().__init__(
            name=f"motor_{self.gripper_id}",
            service_type=ZEROCONF_CONF.MOTOR_SERVICE,
            data_port=ZMQ_DATA_CONF.MOTOR_DATA_PORT,
            http_port=port or HTTP_CONF.MOTOR_PORT,
        )

    def on_init(self):
        """Initialize motor driver."""
        self.driver = _build_driver(serial_port=self.device, auto_set_zero=True)
        if self.preview_enabled:
            self._start_preview()
        logger.info(f"Motor node V2 initialized (gripper_id={self.gripper_id})")

    def on_shutdown(self):
        """Cleanup on shutdown."""
        self._stop_preview()
        if self.driver:
            self.driver.shutdown()

    def _start_preview(self):
        """Start the preview process if display is available."""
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

    def main_loop(self):
        """
        Main control loop at configured frequency.

        Always:
        - Sends command() to maintain CAN communication (watchdog)
        - Publishes motor state via ZMQ
        - Sends to preview (if enabled)

        Fails fast on any error - external supervisor handles restart.
        """
        rate = RateLimiter(self.target_freq)
        get_time = time.time
        preview_iter = 0

        # Always lock gripper position when not recording
        lock_position = True

        while self.is_running:
            # Send command (triggers CAN communication) - fail fast on error
            if lock_position:
                # Position lock: kp=0.8, kd=0.05
                self.driver.command(0.0, 0.0, 0.0, 0.8, 0.05)
            else:
                # Zero torque: free movement
                self.driver.command(0.0, 0.0, 0.0, 0.0, 0.0)

            # Read state and publish - fail fast on error
            state = self.driver.get_state()
            now = get_time()

            # Publish via ZMQ (Recorder will decide whether to record)
            self._seq += 1
            self.publish({
                "type": "motor",
                "gripper_id": self.gripper_id,
                "seq": self._seq,
                "ts": now,
                "pos": state.position,
                "vel": state.velocity,
                "tau": state.torque,
            })

            # Send to preview (decimated, non-critical so drop if full)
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
                        logger.debug("Preview queue full, dropping frame")

            rate.sleep()

    def check_hardware_health(self):
        """Check motor communication by verifying recent data updates."""
        state = self.driver.get_state()
        age = time.time() - state.last_update_time
        if age > 1.0:  # No update in 1 second = problem
            raise TimeoutError(f"Motor data stale: last update {age:.1f}s ago")

    def extra_status(self):
        return {
            "gripper_id": self.gripper_id,
            "target_freq": self.target_freq,
            "seq": self._seq,
        }

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper-id", default=None, help="Gripper ID (e.g., gp00)")
    parser.add_argument("--port", type=int, default=HTTP_CONF.MOTOR_PORT, help="HTTP port")
    parser.add_argument("--preview", action="store_true", help="Enable real-time preview")
    parser.add_argument("--device", default=None, help="Serial port device (e.g., /dev/motor)")
    args = parser.parse_args()

    node = MotorNodeV2(
        gripper_id=args.gripper_id,
        port=args.port,
        preview=args.preview,
        device=args.device,
    )
    node.start()
