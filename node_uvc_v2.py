"""
Stateless UVC Node (V2 Architecture) with H.264 encoding.

Key differences from node_uvc.py (V1):
- No recording state - always publishing encoded video
- H.264 encoding at the node (compressed ZMQ stream)
- Recorder handles file writing (to MCAP)
- Zeroconf service registration
"""
import io
import logging
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import av
import cv2
import numpy as np
from multiprocessing.managers import SharedMemoryManager

from umi.real_world.uvc_camera import UvcCamera
from sensor_base import StatelessSensorNode
from zumi_config import (
    HTTP_CONF,
    PREVIEW_CONF,
    UVC_CONF,
    ZEROCONF_CONF,
    ZMQ_DATA_CONF,
    get_default_gripper_id,
)

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logger = logging.getLogger("UvcV2")


def _is_pi() -> bool:
    try:
        model = Path("/proc/device-tree/model").read_text().lower()
        return "raspberry" in model
    except Exception:
        return False


def _has_nvidia() -> bool:
    return shutil.which("nvidia-smi") is not None


def _select_encoder() -> str:
    """Select best available H.264 encoder. Crash if none available."""
    if _has_nvidia():
        logger.info("Using NVENC (h264_nvenc) encoder")
        return "h264_nvenc"
    if _is_pi():
        logger.info("Using V4L2M2M (h264_v4l2m2m) encoder")
        return "h264_v4l2m2m"
    logger.info("Using software (libx264) encoder")
    return "libx264"


class H264Encoder:
    """
    H.264 encoder using PyAV.

    Encodes BGR frames to H.264 NAL units for streaming.
    """

    def __init__(
        self,
        width: int,
        height: int,
        fps: int,
        codec: str = "libx264",
        bitrate: int = 4_000_000,
    ):
        self.width = width
        self.height = height
        self.fps = fps
        self.codec_name = codec
        self.bitrate = bitrate

        # Create in-memory output container
        self._buffer = io.BytesIO()
        self._container = av.open(self._buffer, mode="w", format="h264")

        # Add video stream
        self._stream = self._container.add_stream(codec, rate=fps)
        self._stream.width = width
        self._stream.height = height
        self._stream.pix_fmt = "yuv420p"
        self._stream.bit_rate = bitrate

        # Codec-specific options
        if codec == "libx264":
            self._stream.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
            }

        self._frame_count = 0
        logger.info(
            f"H264Encoder initialized: {codec} {width}x{height}@{fps}fps, "
            f"{bitrate/1e6:.1f}Mbps"
        )

    def encode(self, rgb_frame: np.ndarray) -> list:
        """
        Encode an RGB frame to H.264 packets.

        Args:
            rgb_frame: numpy array (H, W, 3) in RGB format

        Returns:
            List of (bytes, is_keyframe, pts) tuples for each packet
        """
        # Convert RGB to YUV420P via PyAV
        av_frame = av.VideoFrame.from_ndarray(rgb_frame, format="rgb24")
        av_frame = av_frame.reformat(format="yuv420p")
        av_frame.pts = self._frame_count
        self._frame_count += 1

        packets = []
        for packet in self._stream.encode(av_frame):
            # Get raw H.264 data
            self._buffer.seek(0)
            self._buffer.truncate(0)
            packet_bytes = bytes(packet)

            packets.append((
                packet_bytes,
                packet.is_keyframe,
                packet.pts,
            ))

        return packets

    def flush(self) -> list:
        """Flush encoder and return remaining packets."""
        packets = []
        for packet in self._stream.encode(None):
            packet_bytes = bytes(packet)
            packets.append((
                packet_bytes,
                packet.is_keyframe,
                packet.pts,
            ))
        return packets

    def close(self):
        """Close encoder."""
        try:
            self._container.close()
        except Exception:
            pass


class UvcPreviewThread(threading.Thread):
    """Real-time UVC camera preview in a background thread."""

    def __init__(self, camera: UvcCamera, gripper_id: str, fps: int = 30):
        super().__init__(daemon=True)
        self.camera = camera
        self.gripper_id = gripper_id
        self.fps = fps
        self.stop_event = threading.Event()
        self.window_name = f"UVC Preview: {gripper_id}"

    def run(self):
        cv2.setNumThreads(1)
        vis_data = None
        interval_ms = int(1000 / self.fps)

        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.moveWindow(self.window_name, 50, 50)

        while not self.stop_event.is_set():
            try:
                if not self.camera.is_alive():
                    logger.warning("[Preview] Camera process died, stopping preview")
                    break

                vis_data = self.camera.get_vis(out=vis_data)
                frame = vis_data.get("color")
                if frame is None:
                    time.sleep(0.1)
                    continue

                if len(frame.shape) == 4:
                    frame = frame[0]

                cv2.imshow(self.window_name, frame[:, :, ::-1])
                key = cv2.waitKey(interval_ms) & 0xFF
                if key == ord("q") or key == 27:
                    break
            except Exception as exc:
                logger.warning(f"[Preview] Frame error: {exc}")
                time.sleep(0.1)

        try:
            cv2.destroyWindow(self.window_name)
        except Exception:
            pass

    def stop(self):
        self.stop_event.set()


class UvcNodeV2(StatelessSensorNode):
    """
    Stateless UVC node that publishes encoded video.

    The node:
    - Initializes camera on startup
    - Encodes frames (JPEG or H.264) in main loop
    - Publishes compressed video packets via ZMQ
    - Does NOT manage recording state (Recorder handles that)
    """

    def __init__(
        self,
        gripper_id: str = None,
        port: int = None,
        preview: bool = False,
        codec: str = None,
        use_jpeg: bool = False,
        jpeg_quality: int = 80,
        device: str = None,
    ):
        self.gripper_id = gripper_id or get_default_gripper_id()
        self.preview_enabled = preview
        self.codec = codec  # None = auto-select (for H.264)
        self.use_jpeg = use_jpeg
        self.jpeg_quality = jpeg_quality
        self.device = device  # Camera device path (e.g., /dev/uvc_camera)

        self.shm_manager: Optional[SharedMemoryManager] = None
        self.camera: Optional[UvcCamera] = None
        self.encoder: Optional[H264Encoder] = None
        self.preview_thread: Optional[UvcPreviewThread] = None

        self._seq = 0
        self._frame_idx = 0

        super().__init__(
            name=f"uvc_{self.gripper_id}",
            service_type=ZEROCONF_CONF.UVC_SERVICE,
            data_port=ZMQ_DATA_CONF.UVC_DATA_PORT,
            http_port=port or HTTP_CONF.UVC_PORT,
        )

    def on_init(self):
        """Initialize camera and encoder."""
        # Initialize shared memory manager
        self.shm_manager = SharedMemoryManager()
        self.shm_manager.start()

        # Initialize camera (no video recorder - we encode ourselves)
        self.camera = UvcCamera(
            shm_manager=self.shm_manager,
            dev_video_path=self.device or UVC_CONF.DEVICE,
            resolution=tuple(UVC_CONF.RESOLUTION),
            capture_fps=UVC_CONF.FPS,
            exposure=UVC_CONF.EXPOSURE,
            fourcc=UVC_CONF.FOURCC,
            cap_buffer_size=UVC_CONF.CAP_BUFFER_SIZE,
            put_fps=UVC_CONF.FPS,
            put_downsample=UVC_CONF.PUT_RATE_REGULATE,
            recording_transform=None,
            transform=None,
            video_recorder=None,  # No recorder - we publish via ZMQ
            verbose=False,
        )
        self.camera.start(wait=True)
        logger.info("UVC camera started")

        # Initialize encoder (H.264 or JPEG)
        if self.use_jpeg:
            logger.info(f"Using JPEG encoding (quality={self.jpeg_quality})")
            self.encoder = None  # No H.264 encoder needed
        else:
            codec = self.codec or _select_encoder()
            width, height = UVC_CONF.RESOLUTION
            self.encoder = H264Encoder(
                width=width,
                height=height,
                fps=UVC_CONF.FPS,
                codec=codec,
                bitrate=4_000_000,
            )

        # Start preview if enabled
        if self.preview_enabled:
            self._start_preview()

        codec_name = "jpeg" if self.use_jpeg else self.encoder.codec_name
        logger.info(f"UVC node V2 initialized (gripper_id={self.gripper_id}, codec={codec_name})")

    def on_shutdown(self):
        """Cleanup on shutdown."""
        self._stop_preview()

        if self.encoder:
            try:
                self.encoder.close()
            except Exception:
                pass

        if self.camera:
            try:
                self.camera.stop(wait=True)
            except Exception as exc:
                logger.error(f"Camera stop failed: {exc}")

        if self.shm_manager:
            try:
                self.shm_manager.shutdown()
            except Exception:
                pass

    def _start_preview(self):
        """Start the preview thread."""
        if os.environ.get("DISPLAY") is None:
            logger.warning("[Preview] No display available, skipping preview")
            return

        if not self.camera or not self.camera.is_alive():
            logger.warning("[Preview] Camera not available, skipping preview")
            return

        self._stop_preview()
        self.preview_thread = UvcPreviewThread(
            camera=self.camera,
            gripper_id=self.gripper_id,
            fps=PREVIEW_CONF.UVC_PREVIEW_FPS,
        )
        self.preview_thread.start()
        logger.info("[Preview] UVC preview thread started")

    def _stop_preview(self):
        """Stop the preview thread."""
        if self.preview_thread:
            self.preview_thread.stop()
            self.preview_thread.join(timeout=2.0)
        self.preview_thread = None

    def main_loop(self):
        """
        Main loop: read frames, encode, publish.

        Runs at camera FPS. Each frame is:
        1. Read from camera ring buffer
        2. Encoded (JPEG or H.264)
        3. Published via ZMQ
        """
        interval = 1.0 / UVC_CONF.FPS
        last_frame_time = 0.0
        vis_data = None
        width, height = UVC_CONF.RESOLUTION

        # JPEG encode params
        jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]

        while self.is_running:
            try:
                # Check camera is alive
                if not self.camera.is_alive():
                    raise RuntimeError("Camera process died")

                # Get latest frame
                vis_data = self.camera.get_vis(out=vis_data)
                frame = vis_data.get("color")

                if frame is None:
                    time.sleep(0.01)
                    continue

                # Handle multi-camera array shape (N, H, W, C)
                if len(frame.shape) == 4:
                    frame = frame[0]

                # Use RGB frame directly (camera returns RGB)
                rgb_frame = frame.copy()
                now = time.time()

                if self.use_jpeg:
                    # JPEG encoding - each frame is independent
                    # cv2.imencode expects BGR, so convert RGB->BGR
                    success, jpeg_data = cv2.imencode('.jpg', rgb_frame[:, :, ::-1], jpeg_params)
                    if success:
                        self._seq += 1
                        self._frame_idx += 1
                        self.publish({
                            "type": "image",  # Different type for JPEG
                            "gripper_id": self.gripper_id,
                            "seq": self._seq,
                            "ts": now,
                            "frame_idx": self._frame_idx,
                            "format": "jpeg",
                            "width": width,
                            "height": height,
                            "data": jpeg_data.tobytes(),
                        })
                else:
                    # H.264 encoding (encoder expects RGB)
                    packets = self.encoder.encode(rgb_frame)
                    for packet_bytes, is_keyframe, pts in packets:
                        self._seq += 1
                        self.publish({
                            "type": "video",
                            "gripper_id": self.gripper_id,
                            "seq": self._seq,
                            "ts": now,
                            "frame_idx": self._frame_idx,
                            "is_keyframe": is_keyframe,
                            "pts": pts,
                            "codec": self.encoder.codec_name,
                            "width": self.encoder.width,
                            "height": self.encoder.height,
                            "data": packet_bytes,
                        })
                    self._frame_idx += 1

                # Rate limit
                elapsed = now - last_frame_time
                if elapsed < interval:
                    time.sleep(interval - elapsed)
                last_frame_time = time.time()

            except Exception as exc:
                if not self.is_running:
                    break
                logger.error(f"Main loop error: {exc}")
                raise

    def check_hardware_health(self):
        """Check if camera is healthy."""
        if not self.camera or not self.camera.is_alive():
            raise RuntimeError("Camera process stopped")
        if not self.camera.is_ready:
            raise RuntimeError("Camera not ready")

    def extra_status(self):
        if self.use_jpeg:
            codec = f"jpeg (q={self.jpeg_quality})"
        elif self.encoder:
            codec = self.encoder.codec_name
        else:
            codec = None
        return {
            "gripper_id": self.gripper_id,
            "frame_idx": self._frame_idx,
            "seq": self._seq,
            "codec": codec,
        }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper-id", default=None, help="Gripper ID (e.g., gp00)")
    parser.add_argument("--port", type=int, default=HTTP_CONF.UVC_PORT, help="HTTP port")
    parser.add_argument("--preview", action="store_true", help="Enable real-time preview")
    parser.add_argument(
        "--codec",
        default=None,
        help="H.264 codec (libx264, h264_nvenc, h264_v4l2m2m)",
    )
    parser.add_argument(
        "--jpeg",
        action="store_true",
        help="Use JPEG encoding instead of H.264 (better for Foxglove)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=80,
        help="JPEG quality (1-100, default 80)",
    )
    parser.add_argument("--device", default=None, help="Camera device path (e.g., /dev/uvc_camera)")
    args = parser.parse_args()

    node = UvcNodeV2(
        gripper_id=args.gripper_id,
        port=args.port,
        preview=args.preview,
        codec=args.codec,
        use_jpeg=args.jpeg,
        jpeg_quality=args.jpeg_quality,
        device=args.device,
    )
    node.start()
