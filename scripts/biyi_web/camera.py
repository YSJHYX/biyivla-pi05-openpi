"""One RealSense owner shared by MJPEG, policy requests, and the robot client."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import urlencode
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np
from PIL import Image


class CameraHub:
    def __init__(self, avp_root: Path, log: Any, camera_factory: Any = None):
        self.avp_root = avp_root
        self.log = log
        self._factory = camera_factory
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._cameras: dict[str, Any] = {}
        self._jpeg: dict[str, tuple[int, bytes]] = {}
        self._metrics: dict[str, dict] = {}
        self.state = "stopped"
        self.error: str | None = None
        self.serials: dict[str, str] = {}

    def _camera_factory(self):
        if self._factory is None:
            package = Path(self.avp_root).expanduser().resolve() / "sg100_teleop"
            loaded = sys.modules.get("sg100_teleop")
            if loaded is not None and not Path(loaded.__file__).resolve().is_relative_to(package):
                # Another checkout is already loaded: it is refused, not used in place of this one.
                raise RuntimeError(
                    f"sg100_teleop is already loaded from {Path(loaded.__file__).resolve().parent}, "
                    f"not from the configured AVP-SG100 checkout {package.parent}"
                )
            sys.path.insert(0, str(package.parent))
            from sg100_teleop.camera import realsense_camera

            if not Path(realsense_camera.__file__).resolve().is_relative_to(package):
                raise RuntimeError(f"sg100_teleop was imported from another checkout than {package.parent}")
            self._factory = realsense_camera.RealSenseCamera
        return self._factory

    def devices(self) -> list[dict]:
        import pyrealsense2 as rs

        return [
            {
                "serial": str(device.get_info(rs.camera_info.serial_number)),
                "name": str(device.get_info(rs.camera_info.name)),
            }
            for device in rs.context().query_devices()
        ]

    def start(self, head: str, wrist: str) -> None:
        if not head or not wrist or head == wrist:
            raise ValueError("请选择两台不同的 D455 / D405 相机")
        with self._lock:
            if self._thread and self._thread.is_alive():
                raise ValueError("相机已启动，请先停止相机再更换设备")
            self.state = "starting"
            self.error = None
            self.serials = {"head": head, "wrist": wrist}
            self._jpeg.clear()
            self._metrics.clear()
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="web-camera", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        cameras: dict[str, Any] = {}
        try:
            factory = self._camera_factory()
            for key, model, role in (
                ("head", "RealSense D455", "head"),
                ("wrist", "RealSense D405", "right_wrist"),
            ):
                if self._stop.is_set():
                    return
                camera = factory(
                    role=role,
                    serial=self.serials[key],
                    expected_model=model,
                    width=640,
                    height=480,
                    fps=30,
                    enable_depth=False,
                )
                cameras[key] = camera
                camera.start()
            with self._lock:
                self._cameras = cameras.copy()
                if not self._stop.is_set():
                    self.state = "running"
            self.log("camera", "D455 + D405 RGB 已连接，640×480 @ 30 FPS")
            recent = {key: deque(maxlen=30) for key in cameras}
            last_numbers: dict[str, int] = {}
            while not self._stop.is_set():
                for key, camera in cameras.items():
                    frame = camera.latest_before(time.monotonic_ns())
                    if frame is None or last_numbers.get(key) == frame.frame_number:
                        continue
                    last_numbers[key] = frame.frame_number
                    output = BytesIO()
                    Image.fromarray(frame.color_rgb).save(output, format="JPEG", quality=82)
                    recent[key].append(frame.host_receive_monotonic_ns)
                    span = (recent[key][-1] - recent[key][0]) / 1e9
                    fps = (len(recent[key]) - 1) / span if span > 0 else 0.0
                    with self._lock:
                        self._jpeg[key] = (frame.frame_number, output.getvalue())
                        self._metrics[key] = {
                            "frame_number": frame.frame_number,
                            "timestamp_ns": frame.host_receive_monotonic_ns,
                            "fps": round(fps, 1),
                            "capture_errors": camera.capture_error_count,
                        }
                self._stop.wait(0.008)
        except Exception as exc:
            with self._lock:
                self.error = str(exc)
                self.state = "error"
            self.log("camera", f"相机错误：{exc}")
        finally:
            for camera in reversed(list(cameras.values())):
                try:
                    camera.stop()
                except Exception as exc:
                    self.log("camera", f"释放相机：{exc}")
            with self._lock:
                self._cameras.clear()
                self._jpeg.clear()
                if self.state != "error":
                    self.state = "stopped"

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=15)
            if thread.is_alive():
                raise RuntimeError("相机尚在退出，请稍后重试")
        with self._lock:
            self._thread = None
            self.state = "stopped"
        self.log("camera", "相机已停止并释放")

    def frame(self, key: str, before_ns: int | None = None):
        if key not in ("head", "wrist"):
            raise ValueError("未知相机")
        now = time.monotonic_ns()
        with self._lock:
            camera = self._cameras.get(key)
            frame = camera.latest_before(before_ns if before_ns is not None else now) if camera else None
        if frame is None or now - frame.host_receive_monotonic_ns > 1_000_000_000:
            raise ValueError(f"{key} 相机没有可用的新鲜图像，请检查连接")
        return frame

    def jpeg(self, key: str) -> tuple[int, bytes] | None:
        with self._lock:
            value = self._jpeg.get(key)
            metric = self._metrics.get(key)
            if metric and time.monotonic_ns() - metric["timestamp_ns"] > 1_000_000_000:
                return None
            return value

    def snapshot(self) -> dict:
        with self._lock:
            now = time.monotonic_ns()
            metrics = {}
            for key, metric in self._metrics.items():
                age = round((now - metric["timestamp_ns"]) / 1e6)
                metrics[key] = {**metric, "age_ms": age, "fresh": age < 1000}
            return {
                "state": self.state,
                "error": self.error,
                "serials": self.serials.copy(),
                "streams": metrics,
            }


@dataclass(frozen=True)
class RemoteFrame:
    """One frame of the shared capture, as the dashboard served it.

    ``host_receive_monotonic_ns`` is this host's monotonic clock; ``device_timestamp_ms`` is the
    camera's own clock in milliseconds, with ``device_clock`` saying which clock that is. A server
    that does not provide the device time leaves it ``None``: nothing fills it in. Preview and the
    policy's input do not need it; a G7 takeover does, and is refused without it.
    """

    role: str
    serial: str
    host_receive_monotonic_ns: int
    frame_number: int
    device_timestamp_ms: float | None
    device_clock: str
    color_rgb: np.ndarray


class RemoteCamera:
    """RealSenseCamera-compatible, lossless access to the dashboard's capture ring.

    Only loopback is accepted: monotonic timestamps must belong to this host.
    start/stop never acquire or release the underlying physical device.
    """

    def __init__(self, *, base_url: str, role: str, serial: str, expected_model: str, **_: Any):
        parsed = urlsplit(base_url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("--camera-url 必须是本机 http 地址（共享 monotonic 时钟）")
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
            raise ValueError("--camera-url 只能包含本机地址和端口")
        self.base_url = base_url.rstrip("/")
        self.role = str(role)
        self.key = "head" if role == "head" else "wrist"
        self.serial = serial
        self.expected_model = expected_model

    def start(self) -> None:
        with urlopen(f"{self.base_url}/api/state", timeout=5) as response:
            state = json.load(response)["cameras"]
        if state["state"] != "running" or state["serials"].get(self.key) != self.serial:
            raise RuntimeError("网页相机未启动或序列号与真机客户端不一致")
        self.latest_before(time.monotonic_ns())

    def latest_before(self, timestamp_ns: int):
        query = urlencode({"before_ns": int(timestamp_ns)})
        with urlopen(f"{self.base_url}/api/cameras/raw/{self.key}?{query}", timeout=3) as response:
            body = response.read(2_000_001)
            headers = response.headers
            timestamp = int(headers["X-Frame-Timestamp-Ns"])
            number = int(headers["X-Frame-Number"])
            # The device time is taken as the server wrote it, or left absent. Never estimated.
            device = headers.get("X-Frame-Device-Timestamp-Ms")
            role, served_serial = headers.get("X-Frame-Role"), headers.get("X-Frame-Serial", "")
            device_clock = headers.get("X-Frame-Device-Clock") or "unknown"
        if len(body) > 2_000_000:
            raise RuntimeError("共享相机帧超出大小限制")
        rgb = np.load(BytesIO(body), allow_pickle=False)
        if rgb.dtype != np.uint8 or rgb.shape != (480, 640, 3) or timestamp > timestamp_ns:
            raise RuntimeError("共享相机帧格式或时间戳无效")
        if role is not None and role != self.role:
            raise RuntimeError(f"网页相机角色不符：请求 {self.role}，返回 {role}")
        if served_serial and served_serial != self.serial:
            raise RuntimeError("网页相机序列号与真机客户端不一致")
        return RemoteFrame(
            role=self.role,
            serial=self.serial,
            host_receive_monotonic_ns=timestamp,
            frame_number=number,
            device_timestamp_ms=None if device is None else float(device),
            device_clock=device_clock,
            color_rgb=rgb,
        )

    def stop(self) -> None:
        pass
