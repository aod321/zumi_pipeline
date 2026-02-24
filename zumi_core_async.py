"""
Async Node Service base class with formal state machine.

This module implements the refactored architecture using:
- python-transitions AsyncMachine with queued=True to prevent race conditions
- asyncio for unified concurrency model (single-threaded event loop)
- ThreadPoolExecutor for blocking hardware I/O

Key improvements over zumi_core.py:
1. Explicit state machine prevents invalid transitions
2. All state modifications happen in the same thread (no race conditions)
3. Blocking hardware I/O is isolated in executor threads
4. Clear lifecycle contract for node implementers
"""
import asyncio
import logging
import signal
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import uvicorn
import zmq
import zmq.asyncio
from fastapi import Body, FastAPI, HTTPException
from transitions import MachineError
from transitions.extensions.asyncio import AsyncMachine

from zumi_config import NodeStatus, ZMQ_CONF

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")


# State machine transitions - defines all valid state changes
TRANSITIONS = [
    # Normal lifecycle
    {"trigger": "initialized", "source": "INIT", "dest": "IDLE"},
    {"trigger": "prepare", "source": "IDLE", "dest": "READY"},
    {"trigger": "unprepare", "source": "READY", "dest": "IDLE"},
    {"trigger": "start_recording", "source": "READY", "dest": "RECORDING"},
    {"trigger": "stop_recording", "source": "RECORDING", "dest": "SAVING"},
    {"trigger": "save_complete", "source": "SAVING", "dest": "IDLE"},
    # Error handling
    {"trigger": "error_occurred", "source": "*", "dest": "ERROR"},
    # Recovery
    {"trigger": "start_recovery", "source": "ERROR", "dest": "RECOVERING"},
    {"trigger": "recovery_success", "source": "RECOVERING", "dest": "IDLE"},
    {"trigger": "recovery_failed", "source": "RECOVERING", "dest": "ERROR"},
    # Manual intervention
    {"trigger": "reset_to_idle", "source": ["ERROR", "READY", "SAVING"], "dest": "IDLE"},
    # Discard (abort recording)
    {"trigger": "discard", "source": ["RECORDING", "SAVING", "READY"], "dest": "IDLE"},
]

# Valid states (matches NodeStatus enum)
STATES = ["INIT", "IDLE", "READY", "RECORDING", "SAVING", "ERROR", "RECOVERING"]


class HardwareExecutor:
    """
    Executor for blocking hardware I/O operations.

    All blocking hardware calls (serial, USB, network) should go through this
    executor to avoid blocking the asyncio event loop.

    Usage:
        result = await self._executor.run_blocking(self.driver.get_state)
        result = await self._executor.run_blocking(self.driver.command, 0, 0, 0, kp, kd)
    """

    def __init__(self, max_workers: int = 2, name: str = "hardware"):
        self._pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix=name)
        self._logger = logging.getLogger(f"Executor-{name}")

    async def run_blocking(
        self,
        func,
        *args,
        timeout: float = 5.0,
        **kwargs
    ) -> Any:
        """
        Run a blocking function in the thread pool.

        Args:
            func: Blocking function to call
            *args: Positional arguments for func
            timeout: Maximum time to wait (seconds)
            **kwargs: Keyword arguments for func

        Returns:
            Result from func

        Raises:
            asyncio.TimeoutError: If operation times out
            Exception: Any exception raised by func
        """
        loop = asyncio.get_running_loop()
        try:
            return await asyncio.wait_for(
                loop.run_in_executor(
                    self._pool,
                    lambda: func(*args, **kwargs)
                ),
                timeout=timeout
            )
        except asyncio.TimeoutError:
            self._logger.error(f"Hardware operation timed out after {timeout}s: {func.__name__}")
            raise

    def shutdown(self):
        """Shutdown the executor."""
        self._pool.shutdown(wait=False)


class AsyncNodeService(ABC):
    """
    Async base class for node services with formal state machine.

    This class provides:
    - Explicit state machine (prevents invalid state transitions)
    - Single-threaded asyncio event loop (no race conditions)
    - Hardware I/O isolation via executor
    - Clear lifecycle contract for implementers

    Subclasses must implement:
    - on_init(): Initialize hardware (async, can use run_blocking)
    - main_loop(): Main business logic loop (async)
    - on_start_recording(run_id, episode): Start recording (async)
    - on_stop_recording(): Stop recording and save (async)
    - check_hardware_health_sync(): Sync health check (runs in executor)

    Optional overrides:
    - on_prepare(run_id, episode): Prepare for recording
    - on_discard_run(run_id, episode): Discard recording data
    - on_shutdown(): Cleanup on shutdown
    - on_recover(): Reinitialize after error
    - after_recover(): Post-recovery cleanup
    - extra_status(): Additional status fields
    """

    # Health check configuration
    HEALTH_CHECK_INTERVAL = 5  # seconds between health checks
    HEALTH_CHECK_MAX_FAILURES = 3  # consecutive failures before ERROR

    # Recovery configuration (can be overridden by subclass)
    AUTO_RECOVERY_ENABLED = True
    MAX_RECOVERY_ATTEMPTS = 5
    RECOVERY_BACKOFF_BASE = 2.0  # seconds
    RECOVERY_BACKOFF_MAX = 60.0  # seconds

    # Executor configuration
    EXECUTOR_WORKERS = 2
    EXECUTOR_TIMEOUT = 5.0  # default timeout for hardware operations

    def __init__(self, name: str, host: str = "0.0.0.0", port: int = 8000):
        self.name = name
        self.host = host
        self.port = port

        # Recording state
        self.run_id: Optional[str] = None
        self.episode: Optional[int] = None
        self.last_error: Optional[str] = None

        # Internal state
        self._is_running = False
        self._health_check_failures = 0
        self._recovery_attempts = 0
        self._shutdown_triggered = False

        # Executor for blocking I/O
        self._executor = HardwareExecutor(
            max_workers=self.EXECUTOR_WORKERS,
            name=name
        )

        # Logger
        self.logger = logging.getLogger(self.name)

        # Initialize state machine
        # Using queued=True ensures transitions are processed sequentially
        self._machine = AsyncMachine(
            model=self,
            states=STATES,
            transitions=TRANSITIONS,
            initial="INIT",
            queued=True,  # Critical: prevents concurrent transition race conditions
            send_event=False,
            auto_transitions=False,
        )

        # FastAPI app with lifespan
        self.app = FastAPI(
            title=f"{name} service",
            lifespan=self._lifespan
        )
        self._setup_routes()

        # ZMQ context (will be created in startup)
        self._zmq_ctx: Optional[zmq.asyncio.Context] = None
        self._status_pub: Optional[zmq.asyncio.Socket] = None

        # Background tasks
        self._main_loop_task: Optional[asyncio.Task] = None
        self._health_check_task: Optional[asyncio.Task] = None

        # Signal handling
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    @property
    def is_running(self) -> bool:
        """Whether the node is running."""
        return self._is_running

    @property
    def is_recording(self) -> bool:
        """Whether the node is currently recording."""
        return self.state == "RECORDING"

    @property
    def status(self) -> NodeStatus:
        """Current node status as NodeStatus enum."""
        return NodeStatus(self.state)

    def _signal_handler(self, signum, frame):
        """Handle SIGINT/SIGTERM gracefully."""
        if self._shutdown_triggered:
            return
        self._shutdown_triggered = True
        self.logger.info(f"Signal {signum} received, shutting down...")
        # Schedule shutdown
        if self._is_running:
            asyncio.get_event_loop().call_soon_threadsafe(
                lambda: asyncio.create_task(self._shutdown())
            )

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI):
        """FastAPI lifespan context manager."""
        await self._startup()
        yield
        await self._shutdown()

    async def _startup(self):
        """Initialize the node on startup."""
        self.logger.info("Initializing...")

        # Initialize ZMQ (async context)
        self._zmq_ctx = zmq.asyncio.Context()
        self._status_pub = self._zmq_ctx.socket(zmq.PUB)
        self._status_pub.connect(f"tcp://{ZMQ_CONF.ORCHESTRATOR_IP}:{ZMQ_CONF.STATUS_PORT}")

        try:
            # Call subclass initialization
            await self.on_init()

            # Transition to IDLE
            await self.initialized()
            self._is_running = True

            # Start background tasks
            self._main_loop_task = asyncio.create_task(
                self._main_loop_wrapper(),
                name=f"{self.name}-main-loop"
            )
            self._health_check_task = asyncio.create_task(
                self._health_check_loop(),
                name=f"{self.name}-health-check"
            )

            self.logger.info(f"Node initialized, state={self.state}")
            await self.publish_status()

        except Exception as exc:
            self.last_error = str(exc)
            self.logger.error(f"Init failed: {exc}")
            try:
                await self.error_occurred()
            except MachineError:
                pass
            await self.publish_status()
            raise

    async def _shutdown(self):
        """Shutdown the node."""
        self.logger.info("Shutdown initiated...")
        self._is_running = False

        # Cancel background tasks
        for task in [self._main_loop_task, self._health_check_task]:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        # Publish OFFLINE status
        await self.publish_status(force_status=NodeStatus.OFFLINE)
        await asyncio.sleep(0.05)  # Give ZMQ time to flush

        # Call subclass shutdown
        try:
            await self.on_shutdown()
        except Exception as exc:
            self.logger.error(f"Shutdown error: {exc}")

        # Cleanup executor
        self._executor.shutdown()

        # Cleanup ZMQ
        if self._status_pub:
            self._status_pub.close(linger=0)
        if self._zmq_ctx:
            self._zmq_ctx.term()

        self.logger.info("Shutdown complete.")

    def _setup_routes(self):
        """Setup FastAPI routes."""

        @self.app.get("/health")
        async def health():
            try:
                # Run sync health check in executor
                await self._executor.run_blocking(
                    self.check_hardware_health_sync,
                    timeout=self.EXECUTOR_TIMEOUT
                )
                return {"status": "ok", "node": self.name}
            except Exception as exc:
                raise HTTPException(status_code=503, detail=f"Hardware check failed: {exc}")

        @self.app.get("/status")
        async def status():
            return self.status_payload()

        @self.app.post("/prepare")
        async def prepare_endpoint(payload: Dict[str, Any] = Body(default={})):
            run_id = payload.get("run_id")
            episode = payload.get("episode")

            # Check current state
            if self.state not in ("IDLE",):
                raise HTTPException(
                    status_code=409,
                    detail=f"Cannot prepare from state {self.state}"
                )

            try:
                ok = await self.on_prepare(run_id, episode)
                if not ok:
                    raise HTTPException(status_code=500, detail="Prepare rejected")

                # Store run info and transition
                self.run_id = run_id
                self.episode = episode
                await self.prepare()
                await self.publish_status()
                return {"status": "ok"}

            except MachineError as exc:
                self.logger.error(f"Invalid state transition: {exc}")
                raise HTTPException(status_code=409, detail=str(exc))
            except HTTPException:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                self.logger.error(f"Prepare failed: {exc}")
                try:
                    await self.error_occurred()
                except MachineError:
                    pass
                await self.publish_status()
                raise HTTPException(status_code=500, detail=str(exc))

        @self.app.post("/start")
        async def start_endpoint(payload: Dict[str, Any] = Body(default={})):
            if self.state != "READY":
                raise HTTPException(
                    status_code=409,
                    detail=f"Node not ready (state={self.state})"
                )

            run_id = payload.get("run_id")
            episode = payload.get("episode")
            start_time = payload.get("start_time")

            # Update run info
            self.run_id = run_id
            self.episode = episode

            # Schedule start (don't block)
            asyncio.create_task(
                self._exec_start(run_id, episode, start_time),
                name=f"{self.name}-start"
            )
            return {"status": "accepted", "start_time": start_time}

        @self.app.post("/stop")
        async def stop_endpoint(payload: Dict[str, Any] = Body(default={})):
            if self.state != "RECORDING":
                raise HTTPException(status_code=409, detail="Not recording")

            stop_time = payload.get("stop_time")

            # Schedule stop (don't block)
            asyncio.create_task(
                self._exec_stop(stop_time),
                name=f"{self.name}-stop"
            )
            return {"status": "accepted", "stop_time": stop_time}

        @self.app.post("/discard")
        async def discard_endpoint(payload: Dict[str, Any] = Body(default={})):
            run_id = payload.get("run_id")
            episode = payload.get("episode")

            try:
                await self.on_discard_run(run_id, episode)

                # Reset state
                self.run_id = None
                self.episode = None

                # Transition to IDLE if possible
                if self.state in ("RECORDING", "SAVING", "READY"):
                    await self.discard()
                elif self.state != "ERROR":
                    try:
                        await self.reset_to_idle()
                    except MachineError:
                        pass

                await self.publish_status()
                return {"status": "ok"}

            except Exception as exc:
                self.logger.error(f"Discard failed: {exc}")
                raise HTTPException(status_code=500, detail=str(exc))

        @self.app.post("/download")
        async def download_endpoint():
            try:
                await self.on_start_download()
                return {"status": "ok"}
            except Exception as exc:
                self.logger.error(f"Download trigger failed: {exc}")
                raise HTTPException(status_code=500, detail=str(exc))

        @self.app.post("/recover")
        async def recover_endpoint():
            if self.state not in ("ERROR",):
                raise HTTPException(
                    status_code=400,
                    detail=f"Node not in ERROR state (state={self.state})"
                )

            # Reset attempts to allow manual trigger
            self._recovery_attempts = 0

            # Schedule recovery
            asyncio.create_task(
                self._attempt_recovery(Exception("Manual recovery trigger")),
                name=f"{self.name}-recover"
            )
            return {"status": "recovery_started"}

    async def _exec_start(self, run_id: str, episode: int, start_time: Optional[float] = None):
        """Execute recording start."""
        try:
            # Wait for precise start time if specified
            if start_time:
                now = time.time()
                wait_time = start_time - now
                if wait_time > 0:
                    await asyncio.sleep(wait_time)

            # Transition state first
            await self.start_recording()
            await self.publish_status()

            # Call subclass implementation
            await self.on_start_recording(run_id, episode)

        except MachineError as exc:
            self.logger.error(f"Invalid state transition during start: {exc}")
            self.last_error = str(exc)
            await self.publish_status()
        except Exception as exc:
            self.logger.error(f"Start failed: {exc}")
            self.last_error = str(exc)
            try:
                await self.error_occurred()
            except MachineError:
                pass
            await self.publish_status()

    async def _exec_stop(self, stop_time: Optional[float] = None):
        """Execute recording stop."""
        try:
            # Wait for precise stop time if specified
            if stop_time:
                now = time.time()
                wait_time = stop_time - now
                if wait_time > 0:
                    await asyncio.sleep(wait_time)

            # Transition to SAVING
            await self.stop_recording()
            await self.publish_status()

            # Call subclass implementation
            await self.on_stop_recording()

            # Transition to IDLE
            await self.save_complete()
            self.run_id = None
            self.episode = None
            await self.publish_status()

        except MachineError as exc:
            self.logger.error(f"Invalid state transition during stop: {exc}")
            self.last_error = str(exc)
            await self.publish_status()
        except Exception as exc:
            self.logger.error(f"Stop failed: {exc}")
            self.last_error = str(exc)
            try:
                await self.error_occurred()
            except MachineError:
                pass
            await self.publish_status()

    async def _main_loop_wrapper(self):
        """Wrapper for main loop with error handling and recovery."""
        while self._is_running:
            try:
                await self.main_loop()
                break  # Normal exit
            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.logger.error(f"Main loop error: {exc}")

                # Discard recording if active
                if self.state == "RECORDING":
                    await self._discard_current_recording(f"Main loop error: {exc}")

                self.last_error = str(exc)
                try:
                    await self.error_occurred()
                except MachineError:
                    pass
                await self.publish_status()

                # Attempt recovery
                if await self._attempt_recovery(exc):
                    self.logger.info("Restarting main loop after recovery...")
                    continue
                else:
                    break

    async def _health_check_loop(self):
        """Periodic health check loop."""
        while self._is_running:
            try:
                await asyncio.sleep(self.HEALTH_CHECK_INTERVAL)

                # Skip during recovery
                if self.state == "RECOVERING":
                    continue

                # Run sync health check in executor
                try:
                    await self._executor.run_blocking(
                        self.check_hardware_health_sync,
                        timeout=self.EXECUTOR_TIMEOUT
                    )
                    self._health_check_failures = 0
                    self._recovery_attempts = 0

                    # Auto-recover from ERROR if hardware is now healthy
                    if self.state == "ERROR" and self.run_id is None:
                        self.logger.info("Hardware healthy again, resetting to IDLE")
                        try:
                            await self.reset_to_idle()
                        except MachineError:
                            pass
                        self.last_error = None
                        await self.publish_status()

                except Exception as exc:
                    self._health_check_failures += 1
                    self.logger.warning(
                        f"Health check failed ({self._health_check_failures}/"
                        f"{self.HEALTH_CHECK_MAX_FAILURES}): {exc}"
                    )

                    if self._health_check_failures >= self.HEALTH_CHECK_MAX_FAILURES:
                        # Discard recording if active
                        if self.state == "RECORDING":
                            await self._discard_current_recording(f"Health check failed: {exc}")

                        self.last_error = f"Hardware health check failed: {exc}"
                        self.logger.error(self.last_error)

                        try:
                            await self.error_occurred()
                        except MachineError:
                            pass
                        await self.publish_status()

                        # Attempt recovery
                        await self._attempt_recovery(exc)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                self.logger.error(f"Health check loop error: {exc}")

    async def _discard_current_recording(self, reason: str):
        """Discard current recording due to error."""
        if self.state != "RECORDING":
            return

        self.logger.error("=" * 60)
        self.logger.error("!!! RECORDING ABORTED - DATA DISCARDED !!!")
        self.logger.error(f"Run: {self.run_id}, Episode: {self.episode}")
        self.logger.error(f"Reason: {reason}")
        self.logger.error("=" * 60)

        run_id = self.run_id
        episode = self.episode

        try:
            await self.discard()
        except MachineError:
            pass

        if run_id:
            try:
                await self.on_discard_run(run_id, episode)
            except Exception as exc:
                self.logger.error(f"Discard cleanup failed: {exc}")

        self.run_id = None
        self.episode = None
        await self.publish_status()

    async def _attempt_recovery(self, exc: Exception) -> bool:
        """
        Unified recovery flow with exponential backoff.

        Returns True if recovery succeeded, False otherwise.
        """
        if not await self.can_recover(exc):
            self.logger.info("Recovery not enabled for this error type")
            return False

        # Discard any in-progress recording
        if self.state == "RECORDING":
            await self._discard_current_recording(f"Hardware failure triggered recovery: {exc}")

        if self._recovery_attempts >= self.MAX_RECOVERY_ATTEMPTS:
            self.logger.error(
                f"Max recovery attempts ({self.MAX_RECOVERY_ATTEMPTS}) reached, giving up"
            )
            return False

        self._recovery_attempts += 1

        try:
            await self.start_recovery()
        except MachineError:
            pass
        await self.publish_status()

        # Exponential backoff
        backoff = min(
            self.RECOVERY_BACKOFF_BASE * (2 ** (self._recovery_attempts - 1)),
            self.RECOVERY_BACKOFF_MAX,
        )
        self.logger.info(
            f"Recovery attempt {self._recovery_attempts}/{self.MAX_RECOVERY_ATTEMPTS}, "
            f"waiting {backoff:.1f}s..."
        )
        await asyncio.sleep(backoff)

        try:
            await self._cleanup_for_recovery()
            await self.on_recover()
            await self.after_recover()

            # Recovery succeeded
            self._recovery_attempts = 0
            self._health_check_failures = 0

            await self.recovery_success()
            self.last_error = None
            self.run_id = None
            self.episode = None

            self.logger.info("=" * 40)
            self.logger.info("Recovery successful!")
            self.logger.info("=" * 40)
            await self.publish_status()
            return True

        except Exception as recover_exc:
            self.logger.error(f"Recovery failed: {recover_exc}")
            try:
                await self.recovery_failed()
            except MachineError:
                pass
            self.last_error = f"Recovery failed: {recover_exc}"
            await self.publish_status()
            return False

    async def publish_status(self, force_status: Optional[NodeStatus] = None):
        """Publish current status via ZMQ."""
        try:
            payload = self.status_payload()
            if force_status is not None:
                payload["status"] = force_status.value
            payload["ts"] = time.time()

            if self._status_pub:
                await self._status_pub.send_json(payload)
        except Exception:
            pass

    def status_payload(self) -> Dict[str, Any]:
        """Build status payload."""
        payload = {
            "node": self.name,
            "status": self.state,
            "is_recording": self.is_recording,
            "run_id": self.run_id,
            "episode": self.episode,
            "last_error": self.last_error,
        }
        payload.update(self.extra_status())
        return payload

    def start(self):
        """Start the node (blocking)."""
        uvicorn.run(self.app, host=self.host, port=self.port, log_level="info")

    def get_iso_timestamp(self) -> str:
        """Get current UTC timestamp in ISO format."""
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"

    # ==========================================================================
    # Abstract methods - subclass MUST implement
    # ==========================================================================

    @abstractmethod
    async def on_init(self):
        """
        Initialize hardware.

        Use self._executor.run_blocking() for blocking I/O.
        Raise exception on failure.
        """
        ...

    @abstractmethod
    async def main_loop(self):
        """
        Main business logic loop.

        This runs as an asyncio task. Use:
        - await asyncio.sleep() for timing
        - await self._executor.run_blocking() for hardware I/O
        - Check self._is_running in loop condition

        Exceptions will trigger error handling and potentially recovery.
        """
        ...

    @abstractmethod
    async def on_start_recording(self, run_id: str, episode: int):
        """
        Start recording.

        Called after state transitions to RECORDING.
        Implement data capture initialization here.
        """
        ...

    @abstractmethod
    async def on_stop_recording(self):
        """
        Stop recording and save data.

        Called when state is SAVING.
        State will transition to IDLE after this returns.
        """
        ...

    @abstractmethod
    def check_hardware_health_sync(self):
        """
        Synchronous hardware health check.

        This runs in the executor thread pool.
        Raise exception if hardware is not healthy.
        """
        ...

    # ==========================================================================
    # Optional hooks - subclass can override
    # ==========================================================================

    async def on_prepare(self, run_id: Optional[str], episode: Optional[int]) -> bool:
        """
        Prepare for recording.

        Return True if ready, False to reject.
        """
        return True

    async def on_discard_run(self, run_id: Optional[str], episode: Optional[int]):
        """Discard recording data for the given run/episode."""
        pass

    async def on_start_download(self):
        """Trigger data download (for nodes that support it)."""
        pass

    async def on_shutdown(self):
        """Cleanup on shutdown."""
        pass

    async def can_recover(self, exc: Exception) -> bool:
        """
        Determine if recovery should be attempted.

        Override to filter recoverable exceptions.
        """
        return self.AUTO_RECOVERY_ENABLED

    async def _cleanup_for_recovery(self):
        """Pre-recovery cleanup. Release old resources."""
        pass

    async def on_recover(self):
        """
        Reinitialize hardware after error.

        Recreate driver, reconnect, etc.
        Raise exception if recovery fails.
        """
        pass

    async def after_recover(self):
        """Post-recovery cleanup. Reset buffers, counters, etc."""
        pass

    def extra_status(self) -> Dict[str, Any]:
        """Additional fields for status payload."""
        return {}
