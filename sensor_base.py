"""
Stateless sensor node base class for V2 architecture.

Key differences from NodeHTTPService (V1):
- No recording state (IDLE/READY/RECORDING)
- Always publishing data via ZMQ PUB
- Recorder decides what to record
- Zeroconf service registration for discovery
- Minimal HTTP API (only /health, /status)
"""
import logging
import signal
import socket
import threading
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import msgpack
import uvicorn
import zmq
from fastapi import FastAPI, HTTPException
from zeroconf import ServiceInfo
from zeroconf.asyncio import AsyncZeroconf

from zumi_config import ZEROCONF_CONF

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


class StatelessSensorNode(ABC):
    """
    Base class for stateless sensor nodes (V2 architecture).

    These nodes:
    - Always publish data via ZMQ (no recording state)
    - Register themselves via Zeroconf for discovery
    - Provide minimal HTTP API for health/status checks
    - Let Recorder handle recording decisions
    """

    HEALTH_CHECK_INTERVAL = 5  # seconds between health checks
    HEALTH_CHECK_MAX_FAILURES = 3  # consecutive failures before crash

    # Recovery configuration - disabled by default, let external supervisor handle restarts
    AUTO_RECOVERY_ENABLED = False
    MAX_RECOVERY_ATTEMPTS = 5
    RECOVERY_BACKOFF_BASE = 2.0  # seconds
    RECOVERY_BACKOFF_MAX = 60.0  # seconds

    def __init__(
        self,
        name: str,
        service_type: str,
        data_port: int,
        http_port: int,
        host: str = "0.0.0.0",
    ):
        self.name = name
        self.service_type = service_type
        self.data_port = data_port
        self.http_port = http_port
        self.host = host

        self.is_running = False
        self.last_error: Optional[str] = None
        self._health_check_failures = 0
        self._shutdown_triggered = False
        self._recovery_attempts = 0
        self._in_recovery = False

        self.logger = logging.getLogger(self.name)

        # ZMQ data publisher (binary msgpack for efficiency)
        self.zmq_ctx = zmq.Context()
        self.data_pub = self.zmq_ctx.socket(zmq.PUB)
        self.data_pub.setsockopt(zmq.SNDHWM, 100)  # High water mark
        self.data_pub.bind(f"tcp://*:{data_port}")
        self.logger.info(f"ZMQ PUB bound to tcp://*:{data_port}")

        # Zeroconf service registration
        self.zeroconf: Optional[AsyncZeroconf] = None
        self.service_info: Optional[ServiceInfo] = None

        # FastAPI for health/status
        self.app = FastAPI(title=f"{name} service (V2)")
        self._setup_routes()
        self._setup_lifecycle()

        # Register signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle SIGINT/SIGTERM gracefully."""
        if self._shutdown_triggered:
            return
        self._shutdown_triggered = True
        self.logger.info(f"Signal {signum} received, shutting down...")
        raise KeyboardInterrupt

    def _setup_lifecycle(self):
        @self.app.on_event("startup")
        async def _startup():
            self.logger.info("Initializing...")
            try:
                await self._register_zeroconf()
                self.on_init()
                self.is_running = True
            except Exception as exc:
                self.last_error = str(exc)
                self.logger.error(f"Init failed: {exc}")
                raise

            # Start main loop thread
            self.loop_thread = threading.Thread(
                target=self._main_loop_wrapper, daemon=True
            )
            self.loop_thread.start()

            # Start health check thread
            self._hb_thread = threading.Thread(
                target=self._health_check_loop, daemon=True
            )
            self._hb_thread.start()

        @self.app.on_event("shutdown")
        async def _shutdown():
            self.logger.info("Shutdown signal received.")
            self.is_running = False
            await self._unregister_zeroconf()
            try:
                self.on_shutdown()
            except Exception as exc:
                self.logger.error(f"Shutdown error: {exc}")
            if hasattr(self, "loop_thread"):
                self.loop_thread.join(timeout=3)
            if hasattr(self, "_hb_thread"):
                self._hb_thread.join(timeout=2)
            try:
                self.data_pub.close(linger=0)
                self.zmq_ctx.term()
            except Exception:
                pass
            self.logger.info("Shutdown complete.")

    def _setup_routes(self):
        @self.app.get("/health")
        async def health():
            try:
                self.check_hardware_health()
                return {"status": "ok", "node": self.name}
            except Exception as exc:
                raise HTTPException(
                    status_code=503, detail=f"Hardware check failed: {exc}"
                )

        @self.app.get("/status")
        async def status():
            return self.status_payload()

    async def _register_zeroconf(self):
        """Register service with Zeroconf for discovery (async)."""
        self.zeroconf = AsyncZeroconf()

        # Get local IP address
        local_ip = self._get_local_ip()

        self.service_info = ServiceInfo(
            self.service_type,
            f"{self.name}.{self.service_type}",
            port=self.http_port,
            addresses=[socket.inet_aton(local_ip)],
            properties={
                b"data_port": str(self.data_port).encode(),
                b"node_name": self.name.encode(),
            },
        )
        await self.zeroconf.async_register_service(self.service_info)
        self.logger.info(
            f"Zeroconf registered: {self.name} @ {local_ip}:{self.http_port}"
        )

    async def _unregister_zeroconf(self):
        """Unregister from Zeroconf (async)."""
        if self.zeroconf and self.service_info:
            try:
                await self.zeroconf.async_unregister_service(self.service_info)
                await self.zeroconf.async_close()
            except Exception:
                pass
        self.zeroconf = None
        self.service_info = None

    def _get_local_ip(self) -> str:
        """Get local IP address (prefer non-loopback)."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    def _main_loop_wrapper(self):
        """Wrapper for main loop with error handling and recovery."""
        import os
        while self.is_running:
            try:
                self.main_loop()
                break  # Normal exit
            except Exception as exc:
                self.last_error = str(exc)
                self.logger.error(f"Main loop error: {exc}")

                # Attempt recovery
                if self._attempt_recovery(exc):
                    self.logger.info("Restarting main loop after recovery...")
                    continue  # Recovery succeeded, restart main_loop
                else:
                    # Recovery failed or not enabled, force exit
                    self.logger.error("Unrecoverable error, forcing exit")
                    os._exit(1)

    def _health_check_loop(self):
        """Periodic hardware health check with recovery support."""
        while self.is_running:
            # Skip health check during recovery
            if self._in_recovery:
                time.sleep(0.5)
                continue

            try:
                self.check_hardware_health()
                # Reset failure count on success
                if self._health_check_failures > 0:
                    self.logger.info("Health check passed, resetting failure count")
                self._health_check_failures = 0
            except Exception as exc:
                self._health_check_failures += 1
                self.logger.warning(
                    f"Health check failed ({self._health_check_failures}/"
                    f"{self.HEALTH_CHECK_MAX_FAILURES}): {exc}"
                )
                if self._health_check_failures >= self.HEALTH_CHECK_MAX_FAILURES:
                    self.last_error = f"Hardware health check failed: {exc}"
                    self.logger.error(self.last_error)
                    # Attempt recovery instead of crashing
                    self._attempt_recovery(exc)

            time.sleep(self.HEALTH_CHECK_INTERVAL)

    def publish(self, data: Dict[str, Any], topic: str = ""):
        """
        Publish data to ZMQ.

        Data is serialized with msgpack for efficiency.
        Timestamp is added automatically if not present.

        Args:
            data: Dictionary of data to publish
            topic: Optional topic prefix for filtering
        """
        if "ts" not in data:
            data["ts"] = time.time()
        if "node" not in data:
            data["node"] = self.name

        try:
            payload = msgpack.packb(data, use_bin_type=True)
            if topic:
                self.data_pub.send_multipart([topic.encode(), payload])
            else:
                self.data_pub.send(payload)
        except Exception as exc:
            self.logger.warning(f"Publish failed: {exc}")

    def status_payload(self) -> Dict[str, Any]:
        """Return current status for HTTP /status endpoint."""
        payload = {
            "node": self.name,
            "is_running": self.is_running,
            "last_error": self.last_error,
            "ts": time.time(),
        }
        payload.update(self.extra_status())
        return payload

    def start(self):
        """Start the node (blocking)."""
        uvicorn.run(self.app, host=self.host, port=self.http_port, log_level="info")

    # Abstract methods - subclass must implement
    @abstractmethod
    def on_init(self):
        """Initialize hardware. Raise exception on failure."""
        ...

    @abstractmethod
    def main_loop(self):
        """
        Main sensor loop. Should:
        1. Read data from hardware
        2. Call self.publish(data) to send via ZMQ
        3. Handle rate limiting

        This runs in a daemon thread. If it raises an exception,
        the node will crash (let supervisor restart).
        """
        ...

    @abstractmethod
    def check_hardware_health(self):
        """
        Check if hardware is healthy.
        Raise exception if not healthy.
        Called periodically by health check loop.
        """
        ...

    # Optional hooks
    def on_shutdown(self):
        """Cleanup on shutdown. Override if needed."""
        pass

    def extra_status(self) -> Dict[str, Any]:
        """Extra fields for status payload. Override if needed."""
        return {}

    # Recovery hooks (optional, subclass can override)
    def can_recover(self, exc: Exception) -> bool:  # noqa: ARG002
        """
        Determine if recovery should be attempted for this exception.
        Subclass can override to filter recoverable exceptions.
        Default: return AUTO_RECOVERY_ENABLED.
        """
        return self.AUTO_RECOVERY_ENABLED

    def _cleanup_for_recovery(self):
        """
        Lightweight cleanup before recovery.
        Release old resources but keep ZMQ/FastAPI running.
        Subclass should override to close hardware connections.
        """
        pass

    def on_recover(self):
        """
        Re-initialize hardware / reconnect.
        Subclass implements: recreate driver, rediscover camera, etc.
        Should raise exception if recovery fails.
        """
        pass

    def after_recover(self):
        """
        Post-recovery cleanup.
        Subclass implements: reset timing variables, clear buffers, reset counters.
        """
        pass

    def _attempt_recovery(self, exc: Exception) -> bool:
        """
        Unified recovery flow with exponential backoff.
        Returns True if recovery succeeded, False otherwise.
        """
        if not self.can_recover(exc):
            self.logger.info("Recovery not enabled for this error type")
            return False

        if self._recovery_attempts >= self.MAX_RECOVERY_ATTEMPTS:
            self.logger.error(
                f"Max recovery attempts ({self.MAX_RECOVERY_ATTEMPTS}) reached, giving up"
            )
            return False

        self._in_recovery = True
        self._recovery_attempts += 1

        # Exponential backoff
        backoff = min(
            self.RECOVERY_BACKOFF_BASE * (2 ** (self._recovery_attempts - 1)),
            self.RECOVERY_BACKOFF_MAX,
        )
        self.logger.info(
            f"Recovery attempt {self._recovery_attempts}/{self.MAX_RECOVERY_ATTEMPTS}, "
            f"waiting {backoff:.1f}s..."
        )
        time.sleep(backoff)

        try:
            self._cleanup_for_recovery()
            self.on_recover()
            self.after_recover()

            # Recovery succeeded
            self._recovery_attempts = 0
            self._health_check_failures = 0
            self._in_recovery = False
            self.last_error = None
            self.logger.info("=" * 40)
            self.logger.info("Recovery successful!")
            self.logger.info("=" * 40)
            return True

        except Exception as recover_exc:
            self.logger.error(f"Recovery failed: {recover_exc}")
            self._in_recovery = False
            self.last_error = f"Recovery failed: {recover_exc}"
            return False
