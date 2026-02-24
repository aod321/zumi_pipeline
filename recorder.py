"""
Centralized Recorder (V2 Architecture).

The Recorder:
1. Discovers sensors via Zeroconf
2. Subscribes to ZMQ data streams from all sensors
3. Writes data to MCAP files when recording
4. Provides HTTP API for recording control
5. Provides Foxglove WebSocket for live visualization

Key design:
- Sensors are always publishing (stateless)
- Recorder decides what to record
- All data goes into a single MCAP file per episode
- GoPro metadata is recorded separately (GoPro records internally)
"""
import asyncio
import json
import logging
import signal
import socket
import struct
import threading
import time
from base64 import b64encode
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Type

import cv2
import numpy as np

import google.protobuf.message
import msgpack
import uvicorn
import zmq
from fastapi import Body, FastAPI, HTTPException
from google.protobuf.descriptor import FileDescriptor
from google.protobuf.descriptor_pb2 import FileDescriptorSet
from mcap.writer import Writer
from zeroconf import ServiceInfo, ServiceListener, Zeroconf
from zeroconf.asyncio import AsyncServiceBrowser, AsyncServiceInfo, AsyncZeroconf

# Foxglove WebSocket for live visualization
from foxglove_websocket import run_cancellable
from foxglove_websocket.server import FoxgloveServer, FoxgloveServerListener
from foxglove_websocket.types import ChannelId

# Foxglove schemas for visualization
from foxglove_schemas_protobuf.CompressedImage_pb2 import CompressedImage
from foxglove_schemas_protobuf.CompressedVideo_pb2 import CompressedVideo
from google.protobuf.timestamp_pb2 import Timestamp

from zumi_config import (
    HARDWARE_MASK_CONF,
    RECORDER_CONF,
    STORAGE_CONF,
    ZEROCONF_CONF,
    ZMQ_DATA_CONF,
)

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logger = logging.getLogger("Recorder")


def build_file_descriptor_set(
    message_class: Type[google.protobuf.message.Message],
) -> FileDescriptorSet:
    """Build a FileDescriptorSet representing the message class and its dependencies."""
    file_descriptor_set = FileDescriptorSet()
    seen_dependencies: Set[str] = set()

    def append_file_descriptor(file_descriptor: FileDescriptor):
        for dep in file_descriptor.dependencies:
            if dep.name not in seen_dependencies:
                seen_dependencies.add(dep.name)
                append_file_descriptor(dep)
        file_descriptor.CopyToProto(file_descriptor_set.file.add())

    append_file_descriptor(message_class.DESCRIPTOR.file)
    return file_descriptor_set


# JSON Schema for motor data (Foxglove Plot panel)
FOXGLOVE_MOTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "number"},
        "gripper_id": {"type": "string"},
        "position": {"type": "number"},
        "velocity": {"type": "number"},
        "torque": {"type": "number"},
    },
}


# MCAP schema definitions
MOTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "gripper_id": {"type": "string"},
        "seq": {"type": "integer"},
        "ts": {"type": "number"},
        "pos": {"type": "number"},
        "vel": {"type": "number"},
        "tau": {"type": "number"},
    },
}

VIDEO_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "gripper_id": {"type": "string"},
        "seq": {"type": "integer"},
        "ts": {"type": "number"},
        "frame_idx": {"type": "integer"},
        "is_keyframe": {"type": "boolean"},
        "pts": {"type": "integer"},
        "codec": {"type": "string"},
        "width": {"type": "integer"},
        "height": {"type": "integer"},
        "data": {"type": "string", "contentEncoding": "base64"},
    },
}

GOPRO_META_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "node": {"type": "string"},
        "run_id": {"type": "string"},
        "episode": {"type": "integer"},
        "start_time": {"type": "number"},
        "stop_time": {"type": "number"},
        "gopro_folder": {"type": "string"},
        "gopro_filename": {"type": "string"},
    },
}

# Hardware mask schemas
HARDWARE_MASK_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string"},
        "ts": {"type": "number"},
        "timestamp_ns": {"type": "integer"},
        "sequence": {"type": "integer"},
        "device_count": {"type": "integer"},
        "mask": {"type": "integer"},
        "mask_hex": {"type": "string"},
        "devices": {"type": "object", "additionalProperties": {"type": "boolean"}},
    },
}

FOXGLOVE_HARDWARE_MASK_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "number"},
        "device_count": {"type": "integer"},
        "online_count": {"type": "integer"},
        "mask": {"type": "integer"},
        "devices": {"type": "object", "additionalProperties": {"type": "boolean"}},
    },
}

# JSON Schema for time series data (Foxglove Plot panel)
FOXGLOVE_TIMESERIES_SCHEMA = {
    "type": "object",
    "properties": {
        "timestamp": {"type": "number"},
        "value": {"type": "number"},
    },
}

# UVC no-signal detection
NO_SIGNAL_TIMEOUT = 0.5  # seconds


class HardwareMaskReader:
    """
    Reader for rapid_driver hardware_mask shared memory.

    Shared memory structure (32 bytes, little-endian):
        Bytes 0-3:   magic (u32) = 0x52415044 ("RAPD")
        Byte 4:      version (u8) = 1
        Byte 5:      device_count (u8)
        Bytes 6-7:   padding
        Bytes 8-15:  mask (u64) - device online bitmask
        Bytes 16-23: timestamp_ns (u64)
        Bytes 24-31: sequence (u64) - monotonic counter
    """

    MAGIC = 0x44504152  # "RAPD" as little-endian u32
    VERSION = 1
    STRUCT_FORMAT = "<IBBHQQQ"  # magic, version, device_count, padding, mask, timestamp_ns, sequence
    STRUCT_SIZE = 32

    def __init__(self, shm_path: str, registry_path: str):
        self.shm_path = Path(shm_path)
        self.registry_path = Path(registry_path).expanduser()
        self.device_names: List[str] = []
        self._last_sequence: int = 0
        self._warned_missing = False
        self._warned_registry = False
        self._available = False

        # Load device registry
        self._load_registry()

    def _load_registry(self):
        """Load device names from rapid_driver registry.toml."""
        if not self.registry_path.exists():
            if not self._warned_registry:
                logger.warning(
                    f"[HardwareMask] Registry file not found: {self.registry_path}, "
                    "hardware_mask feature disabled"
                )
                self._warned_registry = True
            self._available = False
            return

        try:
            # Use tomllib (Python 3.11+) or tomli fallback
            try:
                import tomllib
            except ImportError:
                import tomli as tomllib

            with open(self.registry_path, "rb") as f:
                config = tomllib.load(f)

            # Parse [[device]] array format from registry.toml
            # Sort alphabetically to match rapid_driver's ordering (layout.rs:38-39)
            devices = config.get("device", [])
            self.device_names = sorted([d.get("name", f"device_{i}") for i, d in enumerate(devices)])

            if self.device_names:
                logger.info(
                    f"[HardwareMask] Loaded {len(self.device_names)} device names from registry: {self.device_names}"
                )
                self._available = True
            else:
                logger.warning("[HardwareMask] No devices in registry file")
                self._available = False
        except Exception as exc:
            logger.warning(f"[HardwareMask] Failed to load registry: {exc}")
            self._available = False

    def is_available(self) -> bool:
        """Check if hardware_mask feature is available."""
        return self._available

    def read(self) -> Optional[Dict[str, Any]]:
        """
        Read current hardware mask state.

        Returns:
            Dict with mask data if new data available, None otherwise.
        """
        if not self._available:
            return None

        if not self.shm_path.exists():
            if not self._warned_missing:
                logger.warning(
                    f"[HardwareMask] Shared memory not found: {self.shm_path}, "
                    "rapid_driver may not be running"
                )
                self._warned_missing = True
            return None

        try:
            with open(self.shm_path, "rb") as f:
                data = f.read(self.STRUCT_SIZE)

            if len(data) < self.STRUCT_SIZE:
                return None

            magic, version, device_count, _, mask, timestamp_ns, sequence = struct.unpack(
                self.STRUCT_FORMAT, data
            )

            # Validate magic
            if magic != self.MAGIC:
                return None

            # Check for new data (sequence changed)
            if sequence == self._last_sequence:
                return None
            self._last_sequence = sequence

            # Reset warning flag on successful read
            if self._warned_missing:
                logger.info("[HardwareMask] Shared memory available again")
                self._warned_missing = False

            # Build device status dict
            devices = {}
            for i, name in enumerate(self.device_names[:device_count]):
                devices[name] = bool(mask & (1 << i))

            # Count online devices
            online_count = bin(mask).count("1")

            return {
                "type": "hardware_mask",
                "ts": time.time(),
                "timestamp_ns": timestamp_ns,
                "sequence": sequence,
                "device_count": device_count,
                "mask": mask,
                "mask_hex": f"0x{mask:016x}",
                "devices": devices,
                "online_count": online_count,
            }

        except Exception as exc:
            logger.warning(f"[HardwareMask] Read error: {exc}")
            return None


class SensorInfo:
    """Information about a discovered sensor."""

    def __init__(
        self,
        name: str,
        service_type: str,
        host: str,
        http_port: int,
        data_port: int,
    ):
        self.name = name
        self.service_type = service_type
        self.host = host
        self.http_port = http_port
        self.data_port = data_port
        self.zmq_addr = f"tcp://{host}:{data_port}"

    def __repr__(self):
        return f"SensorInfo({self.name} @ {self.zmq_addr})"


class ZeroconfListener(ServiceListener):
    """Zeroconf service discovery listener (async-compatible)."""

    def __init__(self, recorder: "Recorder"):
        self.recorder = recorder

    def add_service(self, zc: Zeroconf, type_: str, name: str):
        # Schedule async service info fetch
        asyncio.create_task(self._async_add_service(zc, type_, name))

    async def _async_add_service(self, zc: Zeroconf, type_: str, name: str):
        """Async handler for service discovery."""
        try:
            info = AsyncServiceInfo(type_, name)
            if await info.async_request(zc, timeout=3000):
                self.recorder._on_service_discovered(type_, name, info)
        except Exception as exc:
            logger.warning(f"Failed to get service info for {name}: {exc}")

    def remove_service(self, zc: Zeroconf, type_: str, name: str):
        self.recorder._on_service_removed(type_, name)

    def update_service(self, zc: Zeroconf, type_: str, name: str):
        # Treat update as remove + add
        self.remove_service(zc, type_, name)
        self.add_service(zc, type_, name)


class Recorder:
    """
    Centralized recorder that subscribes to sensor data and writes MCAP files.

    Usage:
        recorder = Recorder(data_dir=Path("data"))
        recorder.start()  # Blocking

    HTTP API:
        POST /start {"run_id": "...", "episode": 1}
        POST /stop
        GET /status
        GET /sensors
    """

    def __init__(self, data_dir: Path = None):
        self.data_dir = data_dir or STORAGE_CONF.DATA_DIR
        self.is_recording = False
        self.run_id: Optional[str] = None
        self.episode: Optional[int] = None

        # Discovered sensors
        self.sensors: Dict[str, SensorInfo] = {}
        self._sensors_lock = threading.Lock()

        # Zeroconf discovery
        self.zeroconf: Optional[AsyncZeroconf] = None
        self._browsers: List[AsyncServiceBrowser] = []

        # ZMQ subscriber
        self.zmq_ctx = zmq.Context()
        self.data_sub = self.zmq_ctx.socket(zmq.SUB)
        self.data_sub.setsockopt_string(zmq.SUBSCRIBE, "")
        self.data_sub.setsockopt(zmq.RCVTIMEO, 100)  # 100ms timeout

        # MCAP writer
        self._mcap_file = None
        self._mcap_writer: Optional[Writer] = None
        self._mcap_path: Optional[Path] = None
        self._channels: Dict[str, int] = {}
        self._schemas: Dict[str, int] = {}
        self._write_lock = threading.Lock()

        # Recording timestamps for metadata
        self._recording_start_time: Optional[float] = None
        self._recording_stop_time: Optional[float] = None

        # GoPro metadata (received via ZMQ from GoPro node)
        self._gopro_start_time: Optional[float] = None
        self._gopro_stop_time: Optional[float] = None
        self._gopro_filename: Optional[str] = None

        # Receiver thread
        self._receiver_thread: Optional[threading.Thread] = None
        self._is_running = False

        # FastAPI
        self.app = FastAPI(title="Recorder V2")
        self._setup_routes()
        self._setup_lifecycle()

        # Stats
        self._msg_count = 0
        self._last_msg_time = 0.0

        # Foxglove WebSocket server for live visualization
        self._foxglove_enabled = True
        self._foxglove_server: Optional[FoxgloveServer] = None
        self._foxglove_loop: Optional[asyncio.AbstractEventLoop] = None
        self._foxglove_thread: Optional[threading.Thread] = None
        self._foxglove_channels: Dict[str, ChannelId] = {}
        self._foxglove_ready = threading.Event()
        # Decimation for Foxglove (reduce bandwidth)
        # Motor: 150Hz -> 30Hz (every 5th sample)
        # Video: 60Hz -> 10Hz (every 6th frame), only keyframes
        self._foxglove_motor_decimation = 5
        self._foxglove_video_decimation = 6
        self._foxglove_motor_counter = 0
        self._foxglove_video_counter = 0

        # Hardware mask reader
        self._hardware_mask_enabled = HARDWARE_MASK_CONF.ENABLED
        self._hardware_mask_reader: Optional[HardwareMaskReader] = None
        self._hardware_mask_thread: Optional[threading.Thread] = None
        self._hardware_mask_mcap_counter = 0
        self._hardware_mask_foxglove_counter = 0

        # UVC no-signal detection
        self._last_uvc_time: float = 0.0
        self._no_signal_image: Optional[bytes] = None
        self._no_signal_thread: Optional[threading.Thread] = None

        # Signal handler
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        self._shutdown_triggered = False

    def _signal_handler(self, signum, frame):
        if self._shutdown_triggered:
            return
        self._shutdown_triggered = True
        logger.info(f"Signal {signum} received, shutting down...")
        raise KeyboardInterrupt

    def _setup_lifecycle(self):
        @self.app.on_event("startup")
        async def _startup():
            logger.info("Starting Recorder...")
            await self._start_zeroconf()
            self._is_running = True

            # Start hardware mask polling first (to get device names for Foxglove)
            if self._hardware_mask_enabled:
                self._start_hardware_mask()

            # Start Foxglove WebSocket server
            if self._foxglove_enabled:
                self._start_foxglove()

            self._receiver_thread = threading.Thread(
                target=self._receiver_loop, daemon=True
            )
            self._receiver_thread.start()

            # Start no-signal detection thread
            if self._foxglove_enabled:
                self._no_signal_image = self._generate_no_signal_image()
                self._no_signal_thread = threading.Thread(
                    target=self._no_signal_loop, daemon=True
                )
                self._no_signal_thread.start()
                logger.info("[NoSignal] Detection thread started")

            logger.info("Recorder started")

        @self.app.on_event("shutdown")
        async def _shutdown():
            logger.info("Shutting down Recorder...")
            self._is_running = False

            # Stop recording if active
            if self.is_recording:
                self._stop_recording()

            # Stop Foxglove server
            if self._foxglove_enabled:
                self._stop_foxglove()

            # Stop receiver thread
            if self._receiver_thread:
                self._receiver_thread.join(timeout=2.0)

            # Stop no-signal thread
            if self._no_signal_thread:
                self._no_signal_thread.join(timeout=2.0)

            # Stop hardware mask thread
            if self._hardware_mask_thread:
                self._hardware_mask_thread.join(timeout=2.0)

            # Stop Zeroconf
            await self._stop_zeroconf()

            # Close ZMQ
            try:
                self.data_sub.close(linger=0)
                self.zmq_ctx.term()
            except Exception:
                pass

            logger.info("Recorder shutdown complete")

    def _setup_routes(self):
        @self.app.get("/health")
        async def health():
            return {"status": "ok", "node": "recorder"}

        @self.app.get("/status")
        async def status():
            return {
                "is_recording": self.is_recording,
                "run_id": self.run_id,
                "episode": self.episode,
                "mcap_path": str(self._mcap_path) if self._mcap_path else None,
                "msg_count": self._msg_count,
                "sensors": list(self.sensors.keys()),
                "foxglove": {
                    "enabled": self._foxglove_enabled,
                    "ready": self._foxglove_ready.is_set(),
                    "url": f"ws://localhost:{RECORDER_CONF.FOXGLOVE_PORT}" if self._foxglove_enabled else None,
                },
                "ts": time.time(),
            }

        @self.app.get("/sensors")
        async def sensors():
            with self._sensors_lock:
                return {
                    name: {
                        "host": info.host,
                        "http_port": info.http_port,
                        "data_port": info.data_port,
                        "zmq_addr": info.zmq_addr,
                    }
                    for name, info in self.sensors.items()
                }

        @self.app.post("/start")
        async def start(payload: Dict[str, Any] = Body(...)):
            run_id = payload.get("run_id")
            episode = payload.get("episode")

            if not run_id:
                raise HTTPException(status_code=400, detail="run_id is required")
            if episode is None:
                raise HTTPException(status_code=400, detail="episode is required")

            if self.is_recording:
                raise HTTPException(status_code=409, detail="Already recording")

            try:
                self._start_recording(run_id, int(episode))
                return {
                    "status": "ok",
                    "run_id": run_id,
                    "episode": episode,
                    "mcap_path": str(self._mcap_path),
                }
            except Exception as exc:
                logger.error(f"Start recording failed: {exc}")
                raise HTTPException(status_code=500, detail=str(exc))

        @self.app.post("/stop")
        async def stop():
            if not self.is_recording:
                raise HTTPException(status_code=409, detail="Not recording")

            try:
                metadata = self._stop_recording()
                return {
                    "status": "ok",
                    "mcap_path": str(self._mcap_path),
                    "metadata": metadata,
                }
            except Exception as exc:
                logger.error(f"Stop recording failed: {exc}")
                raise HTTPException(status_code=500, detail=str(exc))

    # Zeroconf discovery
    async def _start_zeroconf(self):
        """Start Zeroconf service discovery (async)."""
        self.zeroconf = AsyncZeroconf()
        listener = ZeroconfListener(self)

        # Browse for all sensor types
        service_types = [
            ZEROCONF_CONF.MOTOR_SERVICE,
            ZEROCONF_CONF.UVC_SERVICE,
            ZEROCONF_CONF.GOPRO_SERVICE,
        ]

        for service_type in service_types:
            browser = AsyncServiceBrowser(
                self.zeroconf.zeroconf, service_type, listener
            )
            self._browsers.append(browser)
            logger.info(f"Browsing for {service_type}")

    async def _stop_zeroconf(self):
        """Stop Zeroconf discovery (async)."""
        for browser in self._browsers:
            try:
                await browser.async_cancel()
            except Exception:
                pass
        self._browsers.clear()

        if self.zeroconf:
            try:
                await self.zeroconf.async_close()
            except Exception:
                pass
        self.zeroconf = None

    # Foxglove WebSocket server
    def _start_foxglove(self):
        """Start Foxglove WebSocket server in a separate thread."""
        self._foxglove_thread = threading.Thread(
            target=self._foxglove_thread_main, daemon=True
        )
        self._foxglove_thread.start()

        # Wait for server to be ready
        if not self._foxglove_ready.wait(timeout=5.0):
            logger.warning("Foxglove server failed to start in time")
        else:
            logger.info(
                f"Foxglove WebSocket server started at ws://0.0.0.0:{RECORDER_CONF.FOXGLOVE_PORT}"
            )

    def _stop_foxglove(self):
        """Stop Foxglove WebSocket server."""
        if self._foxglove_loop:
            self._foxglove_loop.call_soon_threadsafe(self._foxglove_loop.stop)
        if self._foxglove_thread:
            self._foxglove_thread.join(timeout=2.0)
        self._foxglove_server = None
        self._foxglove_loop = None
        self._foxglove_thread = None

    def _generate_no_signal_image(self) -> bytes:
        """Generate 640x480 black image with 'No Signal' text as JPEG."""
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        text = "No Signal"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.5
        thickness = 2
        text_size = cv2.getTextSize(text, font, font_scale, thickness)[0]
        x = (640 - text_size[0]) // 2
        y = (480 + text_size[1]) // 2
        cv2.putText(img, text, (x, y), font, font_scale, (255, 255, 255), thickness)
        _, jpeg = cv2.imencode('.jpg', img)
        return jpeg.tobytes()

    def _no_signal_loop(self):
        """Background thread: detect UVC timeout and send no-signal placeholder."""
        while self._is_running:
            try:
                # Check if UVC data is stale
                if self._last_uvc_time > 0:
                    elapsed = time.time() - self._last_uvc_time
                    if elapsed > NO_SIGNAL_TIMEOUT:
                        self._send_no_signal_image()
                time.sleep(0.2)
            except Exception as exc:
                logger.warning(f"[NoSignal] Loop error: {exc}")
                time.sleep(0.2)

    def _send_no_signal_image(self):
        """Send no-signal placeholder image to Foxglove."""
        if not self._foxglove_server or not self._foxglove_loop:
            return
        if not self._no_signal_image:
            return

        channel_id = self._foxglove_channels.get("image")
        if channel_id is None:
            return

        try:
            ts_ns = int(time.time() * 1e9)
            img = CompressedImage()
            img.timestamp.FromNanoseconds(ts_ns)
            img.frame_id = "no_signal"
            img.format = "jpeg"
            img.data = self._no_signal_image

            asyncio.run_coroutine_threadsafe(
                self._foxglove_server.send_message(channel_id, ts_ns, img.SerializeToString()),
                self._foxglove_loop,
            )
        except Exception:
            pass

    # Hardware mask polling
    def _start_hardware_mask(self):
        """Initialize and start hardware mask polling."""
        self._hardware_mask_reader = HardwareMaskReader(
            shm_path=HARDWARE_MASK_CONF.SHM_PATH,
            registry_path=HARDWARE_MASK_CONF.REGISTRY_PATH,
        )

        if not self._hardware_mask_reader.is_available():
            logger.warning("[HardwareMask] Feature disabled due to missing registry file")
            return

        self._hardware_mask_thread = threading.Thread(
            target=self._hardware_mask_loop, daemon=True
        )
        self._hardware_mask_thread.start()
        logger.info("[HardwareMask] Polling thread started")

    def _hardware_mask_loop(self):
        """Background thread: poll hardware mask shared memory."""
        poll_interval = HARDWARE_MASK_CONF.POLL_INTERVAL
        mcap_decimation = HARDWARE_MASK_CONF.MCAP_DECIMATION
        foxglove_decimation = HARDWARE_MASK_CONF.FOXGLOVE_DECIMATION

        while self._is_running:
            try:
                mask_data = self._hardware_mask_reader.read()
                if mask_data is None:
                    time.sleep(poll_interval)
                    continue

                # Send to Foxglove with decimation
                self._hardware_mask_foxglove_counter += 1
                if self._hardware_mask_foxglove_counter >= foxglove_decimation:
                    self._hardware_mask_foxglove_counter = 0
                    if self._foxglove_enabled:
                        self._send_to_foxglove(mask_data)

                # Write to MCAP with decimation
                if self.is_recording:
                    self._hardware_mask_mcap_counter += 1
                    if self._hardware_mask_mcap_counter >= mcap_decimation:
                        self._hardware_mask_mcap_counter = 0
                        self._write_hardware_mask(mask_data)

                time.sleep(poll_interval)

            except Exception as exc:
                logger.warning(f"[HardwareMask] Loop error: {exc}")
                time.sleep(poll_interval)

    def _write_hardware_mask(self, mask_data: Dict[str, Any]):
        """Write hardware mask data to MCAP."""
        channel_id = self._channels.get("hardware_mask")
        if channel_id is None:
            return

        ts_ns = int(mask_data.get("ts", time.time()) * 1e9)

        with self._write_lock:
            if not self._mcap_writer:
                return

            try:
                self._mcap_writer.add_message(
                    channel_id=channel_id,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                    data=json.dumps(mask_data).encode(),
                )
                self._msg_count += 1
            except Exception as exc:
                logger.warning(f"[HardwareMask] MCAP write error: {exc}")

    def _foxglove_thread_main(self):
        """Main function for Foxglove thread."""
        self._foxglove_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._foxglove_loop)

        async def run_server():
            class Listener(FoxgloveServerListener):
                def __init__(self, recorder: "Recorder"):
                    self.recorder = recorder

                async def on_subscribe(self, server: FoxgloveServer, channel_id: ChannelId):
                    logger.info(f"Foxglove client subscribed to channel {channel_id}")

                async def on_unsubscribe(self, server: FoxgloveServer, channel_id: ChannelId):
                    logger.info(f"Foxglove client unsubscribed from channel {channel_id}")

            async with FoxgloveServer(
                "0.0.0.0", RECORDER_CONF.FOXGLOVE_PORT, "Zumi Recorder"
            ) as server:
                self._foxglove_server = server
                server.set_listener(Listener(self))

                # Register motor channels (separate channels for plotting)
                motor_position_chan = await server.add_channel({
                    "topic": "/motor/position",
                    "encoding": "json",
                    "schemaName": "zumi.TimeSeries",
                    "schema": json.dumps(FOXGLOVE_TIMESERIES_SCHEMA),
                })
                self._foxglove_channels["motor_position"] = motor_position_chan

                motor_velocity_chan = await server.add_channel({
                    "topic": "/motor/velocity",
                    "encoding": "json",
                    "schemaName": "zumi.TimeSeries",
                    "schema": json.dumps(FOXGLOVE_TIMESERIES_SCHEMA),
                })
                self._foxglove_channels["motor_velocity"] = motor_velocity_chan

                motor_torque_chan = await server.add_channel({
                    "topic": "/motor/torque",
                    "encoding": "json",
                    "schemaName": "zumi.TimeSeries",
                    "schema": json.dumps(FOXGLOVE_TIMESERIES_SCHEMA),
                })
                self._foxglove_channels["motor_torque"] = motor_torque_chan

                # Register image channel (CompressedImage protobuf for JPEG)
                image_chan = await server.add_channel({
                    "topic": "/uvc/image",
                    "encoding": "protobuf",
                    "schemaName": CompressedImage.DESCRIPTOR.full_name,
                    "schema": b64encode(
                        build_file_descriptor_set(CompressedImage).SerializeToString()
                    ).decode("ascii"),
                    "schemaEncoding": "protobuf",
                })
                self._foxglove_channels["image"] = image_chan

                # Register video channel (CompressedVideo protobuf for H.264 stream)
                video_chan = await server.add_channel({
                    "topic": "/uvc/video",
                    "encoding": "protobuf",
                    "schemaName": CompressedVideo.DESCRIPTOR.full_name,
                    "schema": b64encode(
                        build_file_descriptor_set(CompressedVideo).SerializeToString()
                    ).decode("ascii"),
                    "schemaEncoding": "protobuf",
                })
                self._foxglove_channels["video"] = video_chan

                # Register hardware mask channels (one per device for square wave plotting)
                if self._hardware_mask_reader and self._hardware_mask_reader.is_available():
                    for device_name in self._hardware_mask_reader.device_names:
                        chan = await server.add_channel({
                            "topic": f"/hardware_mask/{device_name}",
                            "encoding": "json",
                            "schemaName": "zumi.TimeSeries",
                            "schema": json.dumps(FOXGLOVE_TIMESERIES_SCHEMA),
                        })
                        self._foxglove_channels[f"hardware_mask_{device_name}"] = chan
                    logger.info(
                        f"Foxglove hardware_mask channels registered: {self._hardware_mask_reader.device_names}"
                    )

                logger.info("Foxglove channels registered: motor(pos/vel/tau), image, video, hardware_mask/*")
                self._foxglove_ready.set()

                # Keep running until stopped
                while True:
                    await asyncio.sleep(1)

        try:
            self._foxglove_loop.run_until_complete(run_server())
        except Exception as exc:
            if self._is_running:
                logger.error(f"Foxglove server error: {exc}")

    def _send_to_foxglove(self, msg: Dict[str, Any]):
        """Send a message to Foxglove (thread-safe, with decimation)."""
        if not self._foxglove_server or not self._foxglove_loop:
            return

        msg_type = msg.get("type", "")
        ts_ns = int(msg.get("ts", time.time()) * 1e9)

        try:
            if msg_type == "motor":
                # Decimate motor data: 150Hz -> 30Hz
                self._foxglove_motor_counter += 1
                if self._foxglove_motor_counter < self._foxglove_motor_decimation:
                    return
                self._foxglove_motor_counter = 0

                ts = msg.get("ts", 0)

                # Send position to /motor/position
                pos_chan = self._foxglove_channels.get("motor_position")
                if pos_chan is not None:
                    payload = json.dumps({"timestamp": ts, "value": msg.get("pos", 0)}).encode()
                    asyncio.run_coroutine_threadsafe(
                        self._foxglove_server.send_message(pos_chan, ts_ns, payload),
                        self._foxglove_loop,
                    )

                # Send velocity to /motor/velocity
                vel_chan = self._foxglove_channels.get("motor_velocity")
                if vel_chan is not None:
                    payload = json.dumps({"timestamp": ts, "value": msg.get("vel", 0)}).encode()
                    asyncio.run_coroutine_threadsafe(
                        self._foxglove_server.send_message(vel_chan, ts_ns, payload),
                        self._foxglove_loop,
                    )

                # Send torque to /motor/torque
                tau_chan = self._foxglove_channels.get("motor_torque")
                if tau_chan is not None:
                    payload = json.dumps({"timestamp": ts, "value": msg.get("tau", 0)}).encode()
                    asyncio.run_coroutine_threadsafe(
                        self._foxglove_server.send_message(tau_chan, ts_ns, payload),
                        self._foxglove_loop,
                    )

            elif msg_type == "image":
                # Update last UVC time for no-signal detection
                self._last_uvc_time = time.time()

                # JPEG image - decimate to reduce bandwidth (60Hz -> 15Hz)
                self._foxglove_video_counter += 1
                if self._foxglove_video_counter < 4:  # Every 4th frame
                    return
                self._foxglove_video_counter = 0

                channel_id = self._foxglove_channels.get("image")
                if channel_id is not None:
                    # Create CompressedImage protobuf for JPEG
                    img = CompressedImage()
                    img.timestamp.FromNanoseconds(ts_ns)
                    img.frame_id = msg.get("gripper_id", "uvc")
                    img.format = "jpeg"
                    img.data = msg.get("data", b"")

                    asyncio.run_coroutine_threadsafe(
                        self._foxglove_server.send_message(
                            channel_id, ts_ns, img.SerializeToString()
                        ),
                        self._foxglove_loop,
                    )

            elif msg_type == "video":
                # H.264 video: only send keyframes, and further decimate
                is_keyframe = msg.get("is_keyframe", False)
                if not is_keyframe:
                    return  # Only send keyframes to reduce bandwidth

                self._foxglove_video_counter += 1
                if self._foxglove_video_counter < self._foxglove_video_decimation:
                    return
                self._foxglove_video_counter = 0

                channel_id = self._foxglove_channels.get("video")
                if channel_id is not None:
                    # Create CompressedVideo protobuf for H.264 stream
                    video = CompressedVideo()
                    video.timestamp.FromNanoseconds(ts_ns)
                    video.frame_id = msg.get("gripper_id", "uvc")
                    video.format = "h264"
                    video.data = msg.get("data", b"")

                    asyncio.run_coroutine_threadsafe(
                        self._foxglove_server.send_message(
                            channel_id, ts_ns, video.SerializeToString()
                        ),
                        self._foxglove_loop,
                    )

            elif msg_type == "hardware_mask":
                # Hardware mask: send to per-device channels for square wave plotting
                ts = msg.get("ts", 0)
                devices = msg.get("devices", {})

                for device_name, is_online in devices.items():
                    channel_id = self._foxglove_channels.get(f"hardware_mask_{device_name}")
                    if channel_id is not None:
                        payload = json.dumps({
                            "timestamp": ts,
                            "value": 1 if is_online else 0,
                        }).encode()
                        asyncio.run_coroutine_threadsafe(
                            self._foxglove_server.send_message(channel_id, ts_ns, payload),
                            self._foxglove_loop,
                        )
        except Exception as exc:
            # Don't spam logs for Foxglove errors
            pass

    def _on_service_discovered(
        self, service_type: str, name: str, info: ServiceInfo
    ):
        """Handle discovered sensor service."""
        try:
            # Extract info
            host = socket.inet_ntoa(info.addresses[0]) if info.addresses else None
            if not host:
                return

            http_port = info.port
            data_port_str = info.properties.get(b"data_port", b"0")
            data_port = int(data_port_str.decode() if data_port_str else 0)

            node_name = info.properties.get(b"node_name", b"").decode()
            if not node_name:
                node_name = name.split(".")[0]

            sensor = SensorInfo(
                name=node_name,
                service_type=service_type,
                host=host,
                http_port=http_port,
                data_port=data_port,
            )

            with self._sensors_lock:
                if node_name not in self.sensors:
                    self.sensors[node_name] = sensor
                    # Connect ZMQ subscriber
                    self.data_sub.connect(sensor.zmq_addr)
                    logger.info(f"Discovered sensor: {sensor}")
                else:
                    # Update existing
                    old_addr = self.sensors[node_name].zmq_addr
                    if old_addr != sensor.zmq_addr:
                        try:
                            self.data_sub.disconnect(old_addr)
                        except Exception:
                            pass
                        self.data_sub.connect(sensor.zmq_addr)
                    self.sensors[node_name] = sensor
                    logger.info(f"Updated sensor: {sensor}")

        except Exception as exc:
            logger.warning(f"Failed to process service {name}: {exc}")

    def _on_service_removed(self, service_type: str, name: str):
        """Handle removed sensor service."""
        node_name = name.split(".")[0]

        with self._sensors_lock:
            if node_name in self.sensors:
                sensor = self.sensors.pop(node_name)
                try:
                    self.data_sub.disconnect(sensor.zmq_addr)
                except Exception:
                    pass
                logger.info(f"Removed sensor: {sensor}")

    # Recording control
    def _start_recording(self, run_id: str, episode: int):
        """Start recording to MCAP file."""
        self.run_id = run_id
        self.episode = episode

        # Create MCAP file path
        ep_tag = f"ep{episode:03d}"
        run_dir = self.data_dir / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        self._mcap_path = run_dir / f"{run_id}_{ep_tag}.mcap"

        # Open MCAP writer
        self._mcap_file = open(self._mcap_path, "wb")
        self._mcap_writer = Writer(self._mcap_file)
        self._mcap_writer.start()

        # Register schemas
        self._schemas["motor"] = self._mcap_writer.register_schema(
            name="zumi.MotorState",
            encoding="jsonschema",
            data=json.dumps(MOTOR_SCHEMA).encode(),
        )
        self._schemas["video"] = self._mcap_writer.register_schema(
            name="zumi.VideoPacket",
            encoding="jsonschema",
            data=json.dumps(VIDEO_SCHEMA).encode(),
        )
        self._schemas["gopro_meta"] = self._mcap_writer.register_schema(
            name="zumi.GoProMetadata",
            encoding="jsonschema",
            data=json.dumps(GOPRO_META_SCHEMA).encode(),
        )
        self._schemas["hardware_mask"] = self._mcap_writer.register_schema(
            name="zumi.HardwareMask",
            encoding="jsonschema",
            data=json.dumps(HARDWARE_MASK_SCHEMA).encode(),
        )

        # Register channels for each discovered sensor
        with self._sensors_lock:
            for sensor_name, sensor in self.sensors.items():
                if "motor" in sensor_name:
                    schema_id = self._schemas["motor"]
                    topic = f"/{sensor_name}/state"
                elif "uvc" in sensor_name:
                    schema_id = self._schemas["video"]
                    topic = f"/{sensor_name}/video"
                elif "gopro" in sensor_name:
                    schema_id = self._schemas["gopro_meta"]
                    topic = f"/{sensor_name}/metadata"
                else:
                    continue

                channel_id = self._mcap_writer.register_channel(
                    topic=topic,
                    message_encoding="json",
                    schema_id=schema_id,
                )
                self._channels[sensor_name] = channel_id

        # Register hardware mask channel if available
        if self._hardware_mask_reader and self._hardware_mask_reader.is_available():
            hardware_mask_channel = self._mcap_writer.register_channel(
                topic="/hardware_mask",
                message_encoding="json",
                schema_id=self._schemas["hardware_mask"],
            )
            self._channels["hardware_mask"] = hardware_mask_channel

        self._recording_start_time = time.time()
        self._gopro_start_time = None
        self._gopro_stop_time = None
        self._gopro_filename = None
        self._msg_count = 0
        self.is_recording = True

        logger.info(f"Recording started: {self._mcap_path}")

    def _stop_recording(self) -> Dict[str, Any]:
        """Stop recording and return metadata."""
        self._recording_stop_time = time.time()
        self.is_recording = False

        # Close MCAP writer
        with self._write_lock:
            if self._mcap_writer:
                self._mcap_writer.finish()
                self._mcap_writer = None
            if self._mcap_file:
                self._mcap_file.close()
                self._mcap_file = None

        # Build metadata
        metadata = {
            "run_id": self.run_id,
            "episode": self.episode,
            "mcap_file": self._mcap_path.name if self._mcap_path else None,
            "msg_count": self._msg_count,
            "sync": {
                "recorder_start": self._recording_start_time,
                "recorder_stop": self._recording_stop_time,
                "gopro_start": self._gopro_start_time,
                "gopro_stop": self._gopro_stop_time,
            },
            "gopro_file": self._gopro_filename,
        }

        # Write metadata file
        if self._mcap_path:
            meta_path = self._mcap_path.with_suffix(".json")
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)
            logger.info(f"Metadata written: {meta_path}")

        logger.info(
            f"Recording stopped: {self._mcap_path} ({self._msg_count} messages)"
        )

        self._channels.clear()
        return metadata

    # Receiver loop
    def _receiver_loop(self):
        """Background thread: receive ZMQ messages and write to MCAP."""
        while self._is_running:
            try:
                raw = self.data_sub.recv()
            except zmq.Again:
                continue  # Timeout
            except Exception as exc:
                if self._is_running:
                    logger.warning(f"ZMQ recv error: {exc}")
                continue

            try:
                msg = msgpack.unpackb(raw, raw=False)
            except Exception as exc:
                logger.warning(f"Msgpack decode error: {exc}")
                continue

            self._last_msg_time = time.time()

            # Always send to Foxglove for live visualization
            if self._foxglove_enabled:
                self._send_to_foxglove(msg)

            # Write to MCAP if recording
            if self.is_recording:
                self._write_message(msg)

    def _write_message(self, msg: Dict[str, Any]):
        """Write a message to MCAP file."""
        node = msg.get("node", "")
        ts = msg.get("ts", time.time())
        ts_ns = int(ts * 1e9)

        with self._write_lock:
            if not self._mcap_writer:
                return

            # Find channel for this node
            channel_id = self._channels.get(node)

            # If no channel, try to match by type
            if channel_id is None:
                msg_type = msg.get("type", "")
                for sensor_name, ch_id in self._channels.items():
                    if msg_type == "motor" and "motor" in sensor_name:
                        channel_id = ch_id
                        break
                    elif msg_type == "video" and "uvc" in sensor_name:
                        channel_id = ch_id
                        break
                    elif msg_type in ("recording_start", "recording_stop") and "gopro" in sensor_name:
                        channel_id = ch_id
                        # Handle GoPro metadata
                        self._handle_gopro_metadata(msg)
                        break

            if channel_id is None:
                return

            # Prepare data for MCAP
            # For video, encode binary data as base64
            mcap_data = msg.copy()
            if "data" in mcap_data and isinstance(mcap_data["data"], bytes):
                import base64
                mcap_data["data"] = base64.b64encode(mcap_data["data"]).decode()

            try:
                self._mcap_writer.add_message(
                    channel_id=channel_id,
                    log_time=ts_ns,
                    publish_time=ts_ns,
                    data=json.dumps(mcap_data).encode(),
                )
                self._msg_count += 1
            except Exception as exc:
                logger.warning(f"MCAP write error: {exc}")

    def _handle_gopro_metadata(self, msg: Dict[str, Any]):
        """Handle GoPro metadata messages."""
        msg_type = msg.get("type")

        if msg_type == "recording_start":
            self._gopro_start_time = msg.get("start_time")
            logger.info(f"GoPro recording started at {self._gopro_start_time}")

        elif msg_type == "recording_stop":
            self._gopro_stop_time = msg.get("stop_time")
            gopro_folder = msg.get("gopro_folder", "")
            gopro_file = msg.get("gopro_filename", "")
            if gopro_file:
                # Construct expected filename after download
                ep_tag = f"ep{self.episode:03d}" if self.episode else "ep001"
                self._gopro_filename = f"{self.run_id}_{ep_tag}_{gopro_file}"
            logger.info(f"GoPro recording stopped, file: {self._gopro_filename}")

    def start(self):
        """Start the recorder (blocking)."""
        uvicorn.run(
            self.app,
            host="0.0.0.0",
            port=RECORDER_CONF.HTTP_PORT,
            log_level="info",
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=STORAGE_CONF.DATA_DIR,
        help="Data directory",
    )
    args = parser.parse_args()

    recorder = Recorder(data_dir=args.data_dir)
    recorder.start()
