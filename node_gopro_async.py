"""
Async GoPro Node using the new AsyncNodeService base class.

This is the simplest node - main_loop just sleeps. GoPro recording
is controlled via HTTP API calls which are already quick operations.
"""
import asyncio
import logging
import socket
import subprocess
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import msgpack
import requests
import zmq
import zmq.asyncio

from zumi_core_async import AsyncNodeService
from zumi_config import (
    GOPRO_CONF,
    HTTP_CONF,
    NodeStatus,
    STORAGE_CONF,
    ZEROCONF_CONF,
    ZMQ_DATA_CONF,
    get_default_gripper_id,
    get_gripper_mapping,
)
from fastapi import Body, HTTPException
from zeroconf import ServiceInfo, Zeroconf

logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
logger = logging.getLogger("GoProAsync")


class GoProController:
    """
    Synchronous GoPro controller using HTTP API.

    All methods are blocking and should be called via executor.run_blocking().
    """

    def __init__(self, ip: Optional[str] = None, sn: Optional[str] = None):
        self.ip = ip
        self.sn = sn
        self.session = requests.Session()

        if not self.ip:
            if self.sn:
                self.ip = self._get_ip_from_sn(self.sn)
                logger.info(f"Derived IP {self.ip} from SN {self.sn}")
            else:
                self.ip = self._discover_ip()
        if not self.ip:
            raise RuntimeError("GoPro IP not found. Please connect camera via USB.")

        self.base_url = f"http://{self.ip}:8080"
        self._check_connection()

    def _get_ip_from_sn(self, sn: str) -> Optional[str]:
        if len(sn) < 3 or not sn[-3:].isdigit():
            return None
        return f"172.2{sn[-3:-2]}.1{sn[-2:]}.51"

    def _discover_ip(self) -> Optional[str]:
        logger.info("Auto-discovering GoPro...")
        try:
            cmd = "ip -4 --oneline link | grep -v 'state DOWN' | grep -v LOOPBACK | grep -v 'NO-CARRIER'"
            output = subprocess.check_output(cmd, shell=True).decode("utf-8")
            for line in output.strip().split("\n"):
                if "inet" not in line:
                    try:
                        dev = line.split(":")[1].strip()
                        ip_out = subprocess.check_output(
                            f"ip -4 addr show dev {dev}", shell=True
                        ).decode("utf-8")
                    except Exception:
                        continue
                else:
                    ip_out = line
                match = re.search(r"inet (172\.2\d\.1\d\d)\.\d+", ip_out)
                if match:
                    subnet = match.group(1)
                    return f"{subnet}.51"
        except Exception:
            pass
        return None

    def _check_connection(self):
        try:
            self.session.get(
                f"{self.base_url}/gopro/camera/control/wired_usb?p=1", timeout=2
            )
            resp = self.session.get(f"{self.base_url}/gopro/camera/info", timeout=2)
            resp.raise_for_status()
            logger.info(f"GoPro Connected: {self.ip}")
        except Exception as exc:
            raise RuntimeError(f"GoPro connection failed: {exc}")

    def sync_time(self):
        logger.info("Synchronizing camera time with system time...")
        try:
            now = datetime.now()
            date_str = now.strftime("%Y_%m_%d")
            time_str = now.strftime("%H_%M_%S")
            tz_offset_sec = time.timezone
            is_dst = 1 if (time.localtime().tm_isdst > 0 and time.daylight) else 0
            tzone = int(-tz_offset_sec / 60)

            url = f"{self.base_url}/gopro/camera/set_date_time"
            params = {"date": date_str, "time": time_str, "tzone": tzone, "dst": is_dst}
            resp = self.session.get(url, params=params, timeout=5)
            resp.raise_for_status()
            logger.info("Camera time synchronized successfully.")
        except Exception as exc:
            logger.error(f"Error synchronizing camera time: {exc}")

    def send_labs_command(self, code: str) -> bool:
        logger.info(f"Sending Labs command: {code}")
        try:
            url = f"{self.base_url}/gopro/qrcode"
            params = {"labs": 1, "code": code}
            resp = self.session.get(url, params=params, timeout=5)
            resp.raise_for_status()
            logger.info(f"Labs command sent successfully. Response: {resp.text}")
            return True
        except Exception as exc:
            logger.error(f"Error sending Labs command: {exc}")
            return False

    def mute_audio(self, mask: int = 15) -> bool:
        return self.send_labs_command(f"oMMUTE={mask}")

    def start(self):
        try:
            resp = self.session.get(
                f"{self.base_url}/gopro/camera/shutter/start", timeout=2
            )
            if resp.status_code != 200:
                time.sleep(0.5)
                self.session.get(
                    f"{self.base_url}/gopro/camera/shutter/start", timeout=2
                )
        except Exception as exc:
            logger.error(f"Start Recording Failed: {exc}")

    def stop(self):
        try:
            self.session.get(f"{self.base_url}/gopro/camera/shutter/stop", timeout=2)
        except Exception as exc:
            logger.error(f"Stop Recording Failed: {exc}")

    def get_last_media_info(self) -> Optional[Dict[str, Any]]:
        try:
            resp = self.session.get(
                f"{self.base_url}/gopro/media/last_captured", timeout=3
            )
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            logger.error(f"Get last media failed: {exc}")
            return None

    def download_file(self, folder: str, filename: str, save_path: Path):
        url = f"{self.base_url}/videos/DCIM/{folder}/{filename}"
        with self.session.get(url, stream=True, timeout=(10, None)) as resp:
            resp.raise_for_status()
            with open(save_path, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)


class GoProNodeAsync(AsyncNodeService):
    """
    Async GoPro node using state machine.

    GoPro is the simplest node:
    - main_loop just sleeps (no continuous data capture)
    - Recording controlled via HTTP API calls
    - Download happens in background
    """

    # GoPro reconnection is slower, use larger backoff
    RECOVERY_BACKOFF_BASE = 3.0
    RECOVERY_BACKOFF_MAX = 30.0

    def __init__(
        self,
        gripper_id: Optional[str] = None,
        mute_on_start: bool = True,
        port: Optional[int] = None,
    ):
        self.gripper_id = gripper_id or get_default_gripper_id()
        self.mute_on_start = mute_on_start
        self.current_run_id: Optional[str] = None
        self.current_episode: Optional[int] = None
        self.is_downloading = False
        self.download_history: Dict[tuple, tuple] = {}  # {(run_id, episode): (folder, filename)}
        self._download_task: Optional[asyncio.Task] = None

        # Camera controller (initialized in on_init)
        self.cam: Optional[GoProController] = None

        # Zeroconf service registration
        self.zeroconf: Optional[Zeroconf] = None
        self.service_info: Optional[ServiceInfo] = None

        # ZMQ metadata publisher (for Recorder)
        self._meta_ctx: Optional[zmq.asyncio.Context] = None
        self._metadata_pub: Optional[zmq.asyncio.Socket] = None

        super().__init__(
            name=f"gopro_{self.gripper_id}",
            host=HTTP_CONF.GOPRO_HOST,
            port=port or HTTP_CONF.GOPRO_PORT,
        )

        # Setup custom routes
        self._setup_gopro_routes()

    def _setup_gopro_routes(self):
        """Setup GoPro-specific routes."""

        # Remove default download route and add custom one
        # Note: We need to handle this differently since routes are set up in parent

        @self.app.post("/download", include_in_schema=False)
        async def download_custom(payload: Dict[str, Any] = Body(default={})):
            run_id = payload.get("run_id")
            episode = payload.get("episode")
            redownload = payload.get("redownload", False)

            if run_id is None or episode is None:
                raise HTTPException(
                    status_code=400, detail="run_id and episode are required"
                )

            try:
                await self._start_download(
                    run_id=run_id, episode=episode, redownload=redownload
                )
            except ValueError as exc:
                logger.error(f"Download trigger failed: {exc}")
                raise HTTPException(status_code=404, detail=str(exc))
            except Exception as exc:
                logger.error(f"Download trigger failed: {exc}")
                raise HTTPException(status_code=500, detail=str(exc))
            return {"status": "ok"}

    def _get_local_ip(self) -> str:
        """Get local IP address."""
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    def _register_zeroconf(self):
        """Register service with Zeroconf."""
        self.zeroconf = Zeroconf()
        local_ip = self._get_local_ip()

        self.service_info = ServiceInfo(
            ZEROCONF_CONF.GOPRO_SERVICE,
            f"{self.name}.{ZEROCONF_CONF.GOPRO_SERVICE}",
            port=self.port,
            addresses=[socket.inet_aton(local_ip)],
            properties={
                b"data_port": str(ZMQ_DATA_CONF.GOPRO_META_PORT).encode(),
                b"node_name": self.name.encode(),
            },
        )
        self.zeroconf.register_service(self.service_info)
        logger.info(f"Zeroconf registered: {self.name} @ {local_ip}:{self.port}")

    def _unregister_zeroconf(self):
        """Unregister from Zeroconf."""
        if self.zeroconf and self.service_info:
            try:
                self.zeroconf.unregister_service(self.service_info)
                self.zeroconf.close()
            except Exception:
                pass
        self.zeroconf = None
        self.service_info = None

    async def _publish_metadata(self, data: Dict[str, Any]):
        """Publish metadata via ZMQ for Recorder."""
        if "ts" not in data:
            data["ts"] = time.time()
        if "node" not in data:
            data["node"] = self.name
        try:
            if self._metadata_pub:
                payload = msgpack.packb(data, use_bin_type=True)
                await self._metadata_pub.send(payload)
        except Exception as exc:
            logger.warning(f"Metadata publish failed: {exc}")

    # ==========================================================================
    # AsyncNodeService implementation
    # ==========================================================================

    async def on_init(self):
        """Initialize GoPro camera."""
        sn = GOPRO_CONF.SN
        ip = GOPRO_CONF.IP

        # Initialize camera (blocking I/O)
        self.cam = await self._executor.run_blocking(
            GoProController, ip=ip, sn=sn, timeout=10.0
        )

        # Sync time and mute audio
        await self._executor.run_blocking(self.cam.sync_time, timeout=10.0)
        if self.mute_on_start:
            logger.info("Attempting to mute all audio channels (Labs feature)...")
            await self._executor.run_blocking(self.cam.mute_audio, 15, timeout=10.0)
        else:
            logger.info("Skipping audio mute (disabled by user).")

        # Initialize ZMQ metadata publisher
        self._meta_ctx = zmq.asyncio.Context()
        self._metadata_pub = self._meta_ctx.socket(zmq.PUB)
        self._metadata_pub.setsockopt(zmq.SNDHWM, 100)
        self._metadata_pub.bind(f"tcp://*:{ZMQ_DATA_CONF.GOPRO_META_PORT}")

        # Register with Zeroconf
        self._register_zeroconf()

        logger.info("GoPro node initialized.")

    async def main_loop(self):
        """
        GoPro main loop - just sleep.

        GoPro doesn't need continuous data capture; recording is controlled
        via start/stop commands.
        """
        while self._is_running:
            await asyncio.sleep(1.0)

    async def on_prepare(self, run_id: Optional[str], episode: Optional[int]) -> bool:
        """Check GoPro connection before recording."""
        try:
            await self._executor.run_blocking(self.cam._check_connection, timeout=5.0)
            return True
        except Exception as exc:
            logger.error(f"Prepare failed: {exc}")
            return False

    async def on_start_recording(self, run_id: str, episode: int):
        """Start GoPro recording."""
        self.current_run_id = run_id
        self.current_episode = episode
        start_time = time.time()

        # Start camera recording (non-blocking, fire and forget)
        asyncio.create_task(
            self._executor.run_blocking(self.cam.start, timeout=5.0)
        )

        ep_tag = f"ep{episode:03d}" if episode is not None else "ep001"
        logger.info(f"[Record] STARTED Run: {run_id} {ep_tag}")

        # Publish metadata to Recorder
        await self._publish_metadata({
            "type": "recording_start",
            "run_id": run_id,
            "episode": episode,
            "start_time": start_time,
        })

    async def on_stop_recording(self):
        """Stop GoPro recording and save metadata."""
        if not self.current_run_id:
            logger.warning("[Record] Stop called but no active run; ignoring.")
            return

        logger.info("[Record] Stopping...")
        stop_time = time.time()
        run_id = self.current_run_id
        episode = self.current_episode

        try:
            # Stop camera
            await self._executor.run_blocking(self.cam.stop, timeout=5.0)
            await asyncio.sleep(1.5)  # Wait for camera to finalize

            # Get last media info
            info = await self._executor.run_blocking(
                self.cam.get_last_media_info, timeout=5.0
            )

            if info and info.get("file"):
                folder = info["folder"]
                filename = info["file"]
                # Save to history for potential re-download
                self.download_history[(run_id, episode)] = (folder, filename)
                logger.info(f"[Record] Video queued for download: {filename}")

                # Publish metadata to Recorder
                await self._publish_metadata({
                    "type": "recording_stop",
                    "run_id": run_id,
                    "episode": episode,
                    "stop_time": stop_time,
                    "gopro_folder": folder,
                    "gopro_filename": filename,
                })
            else:
                logger.error("[Record] Could not retrieve filename for this run!")
                raise RuntimeError("Failed to get GoPro media info")

        finally:
            self.current_run_id = None
            self.current_episode = None

    def check_hardware_health_sync(self):
        """Check GoPro connection (sync, runs in executor)."""
        self.cam._check_connection()

    async def on_discard_run(self, run_id: Optional[str], episode: Optional[int]):
        """Discard GoPro recording."""
        # Stop recording if active
        if self.state == "RECORDING":
            logger.info(f"[Discard] Stopping recording for {run_id} ep{episode}...")
            try:
                await self._executor.run_blocking(self.cam.stop, timeout=5.0)
            except Exception as exc:
                logger.warning(f"[Discard] Stop camera failed: {exc}")
            self.current_run_id = None
            self.current_episode = None

        # Remove from download history
        if episode is not None:
            self.download_history.pop((run_id, episode), None)
        else:
            keys_to_delete = [key for key in self.download_history if key[0] == run_id]
            for key in keys_to_delete:
                self.download_history.pop(key, None)

        # Delete files from disk
        try:
            run_dir = STORAGE_CONF.DATA_DIR / run_id
            if episode is not None:
                ep_tag = f"ep{int(episode):03d}"
                patterns = [
                    f"{run_id}_{ep_tag}_{self.gripper_id}_*.MP4",
                    f"{run_id}_{ep_tag}_{self.gripper_id}_*_imu.json",
                ]
            else:
                patterns = [
                    f"{run_id}_*_{self.gripper_id}_*.MP4",
                    f"{run_id}_*_{self.gripper_id}_*_imu.json",
                ]
            for pattern in patterns:
                for path in run_dir.glob(pattern):
                    try:
                        path.unlink()
                        logger.info(f"[Discard] Deleted: {path}")
                    except FileNotFoundError:
                        continue
        except Exception as exc:
            logger.error(f"[Discard] Cleanup failed: {exc}")

    async def on_shutdown(self):
        """Cleanup on shutdown."""
        self._unregister_zeroconf()

        # Cancel any running download
        if self._download_task and not self._download_task.done():
            self._download_task.cancel()
            try:
                await self._download_task
            except asyncio.CancelledError:
                pass

        # Close ZMQ
        if self._metadata_pub:
            self._metadata_pub.close(linger=0)
        if self._meta_ctx:
            self._meta_ctx.term()

        logger.info("GoPro node shutdown.")

    async def can_recover(self, exc: Exception) -> bool:
        """Recover from network/connection errors."""
        return isinstance(exc, (RuntimeError, requests.RequestException, OSError))

    async def _cleanup_for_recovery(self):
        """Close old session before recovery."""
        try:
            if self.cam and hasattr(self.cam, "session"):
                self.cam.session.close()
        except Exception:
            pass

    async def on_recover(self):
        """Reconnect to GoPro."""
        logger.info("Reconnecting to GoPro...")
        sn = GOPRO_CONF.SN
        ip = GOPRO_CONF.IP

        self.cam = await self._executor.run_blocking(
            GoProController, ip=ip, sn=sn, timeout=10.0
        )
        await self._executor.run_blocking(self.cam.sync_time, timeout=10.0)
        if self.mute_on_start:
            await self._executor.run_blocking(self.cam.mute_audio, 15, timeout=10.0)

        logger.info("GoPro reconnected")

    async def after_recover(self):
        """Reset download state after recovery."""
        self.is_downloading = False
        self.current_run_id = None
        self.current_episode = None

    def extra_status(self) -> Dict[str, Any]:
        return {"is_downloading": self.is_downloading}

    # ==========================================================================
    # Download handling
    # ==========================================================================

    async def _start_download(
        self, run_id: str, episode: int, redownload: bool = False
    ):
        """Start download for a specific episode."""
        key = (run_id, episode)
        if key not in self.download_history:
            raise ValueError("Episode not found in download history")

        if self.is_downloading:
            logger.info("[Download] Download already in progress.")
            return

        folder, filename = self.download_history[key]

        if redownload:
            await self._delete_existing_files(run_id, episode)

        # Start download task
        self._download_task = asyncio.create_task(
            self._download_worker(run_id, episode, folder, filename)
        )

    async def _delete_existing_files(self, run_id: str, episode: int):
        """Remove existing downloaded files for re-download."""
        ep_tag = f"ep{int(episode):03d}"
        run_dir = STORAGE_CONF.DATA_DIR / run_id
        for path in run_dir.glob(f"{run_id}_{ep_tag}_{self.gripper_id}_*.MP4"):
            try:
                path.unlink()
                logger.info(f"[Redownload] Deleted: {path}")
            except Exception:
                pass

    async def _download_worker(
        self, run_id: str, episode: int, folder: str, filename: str
    ):
        """Download worker coroutine."""
        self.is_downloading = True
        await self.publish_status()

        try:
            await self._download_one(run_id, episode, folder, filename)
        finally:
            self.is_downloading = False
            await self.publish_status()

    async def _download_one(
        self, run_id: str, episode: int, folder: str, filename: str
    ):
        """Download a single video file."""
        ep_tag = f"ep{int(episode):03d}"
        save_name = f"{run_id}_{ep_tag}_{self.gripper_id}_{filename}"

        run_dir = STORAGE_CONF.DATA_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        save_path = run_dir / save_name

        if save_path.exists():
            logger.info(f"[Download] Already exists, skipping: {save_name}")
            return

        logger.info(f"[Download] Downloading {filename} -> {save_name} ...")
        try:
            # Run blocking download in executor
            await self._executor.run_blocking(
                self.cam.download_file,
                folder,
                filename,
                save_path,
                timeout=600.0,  # 10 minutes max for large files
            )
            logger.info(f"[Download] Success: {save_name}")
        except Exception as exc:
            logger.error(f"[Download] Failed {save_name}: {exc}")
            if save_path.exists():
                try:
                    save_path.unlink()
                    logger.info(f"[Download] Removed incomplete file: {save_path}")
                except Exception:
                    pass


# ==========================================================================
# Validation (unchanged from original)
# ==========================================================================


def _find_episode_video(
    run_id: str, episode: int, gripper_id: Optional[str] = None
) -> Optional[Path]:
    gripper_id = gripper_id or get_default_gripper_id()
    ep_tag = f"ep{int(episode):03d}"
    run_dir = STORAGE_CONF.DATA_DIR / run_id
    candidates = sorted(run_dir.glob(f"{run_id}_{ep_tag}_{gripper_id}_*.MP4"))
    if not candidates:
        candidates = sorted(run_dir.glob(f"{run_id}_{ep_tag}_*.MP4"))
    if not candidates:
        candidates = sorted(run_dir.glob(f"{run_id}_*.MP4"))
    return candidates[0] if candidates else None


def validate(run_id: str, episode: int, gripper_id: Optional[str] = None):
    from validator import (
        ValidationResult,
        check_video_decoding,
        extract_imu,
        get_imu_start_time,
    )

    gripper_id = gripper_id or get_default_gripper_id()
    video_path = _find_episode_video(run_id, episode, gripper_id)
    if not video_path or not video_path.exists():
        return ValidationResult(False, "video_missing", "GoPro video not found")
    if video_path.stat().st_size < 1024:
        return ValidationResult(False, "video_corrupt", "GoPro video too small")

    if not check_video_decoding(video_path):
        return ValidationResult(False, "video_corrupt", "GoPro video decode failed")

    imu_json = video_path.with_name(video_path.name.replace(".MP4", "_imu.json"))
    if not imu_json.exists():
        if not extract_imu(video_path, imu_json):
            return ValidationResult(
                False, "imu_extraction_failed", "GoPro IMU extract failed"
            )
    imu_start = get_imu_start_time(imu_json)
    if not imu_start:
        return ValidationResult(False, "imu_invalid", "GoPro IMU invalid")

    return ValidationResult(True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gripper-id", default=None, help="Gripper ID (e.g., gp00)")
    parser.add_argument(
        "--port", type=int, default=HTTP_CONF.GOPRO_PORT, help="HTTP port"
    )
    parser.add_argument(
        "--no-mute", action="store_true", help="Disable audio mute on start"
    )
    args = parser.parse_args()

    node = GoProNodeAsync(
        gripper_id=args.gripper_id,
        mute_on_start=not args.no_mute,
        port=args.port,
    )
    node.start()
