"""Local HTTP control plane; model and robot retain their existing environments."""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Callable
import contextlib
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from io import BytesIO
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs
from urllib.parse import urlsplit
from urllib.request import urlopen

import numpy as np

from scripts.biyi_real.emergency_stop import DEFAULT_SNAPSHOT_DIR
from scripts.biyi_real.run_pi05_real import CLOSURE_SOURCES
from scripts.biyi_real.run_pi05_real import DAGGER_MODE_KEYS
from scripts.biyi_web import model_catalog
from scripts.biyi_web.camera import CameraHub
from scripts.biyi_web.evaluation import STEP_CONFIG as EVALUATION_STEPS
from scripts.biyi_web.evaluation import evaluation_file
from scripts.biyi_web.evaluation import save_evaluation

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_ROOT = Path(__file__).with_name("static")
CLIENT_ROOT = REPO_ROOT / "packages" / "openpi-client" / "src"
sys.path.insert(0, str(CLIENT_ROOT))


@dataclass
class Settings:
    checkpoint_root: Path = REPO_ROOT / "checkpoints"
    policy_python: str = "/home/khan/openpi/.venv/bin/python"
    robot_python: str = sys.executable
    avp_root: Path = Path("/home/khan/AVP-SG100")
    host: str = "127.0.0.1"
    port: int = 7860
    policy_port: int = 8000
    emergency_snapshot_dir: Path = DEFAULT_SNAPSHOT_DIR
    g05_root: Path = REPO_ROOT.parent / "TestVLA"
    g05_checkpoint_root: Path | None = None
    g05_python: str | None = None
    evaluation_dir: Path = REPO_ROOT / "data" / "evaluations"
    dagger_sim_socket: Path | None = None
    dagger_live: bool = False
    glove_port: str | None = None
    glove_sdk_dir: Path | None = None
    aperture_neutral_mm: float | None = None
    aperture_active_mm: float | None = None
    closure_source: str | None = None
    closure_evidence: Path | None = None
    dagger_mode: str | None = None
    policy_grasp_mode: str | None = None
    dagger_raw_dir: Path = REPO_ROOT / "data" / "g7_dagger"
    dagger_data_dir: Path | None = None
    station_lock: bool = False


# Where kept DAgger data lands, and what the operator may name as its folder. The default is the
# expanded archive partition (ext4, mounted at boot with nofail); the simulated console keeps its
# rehearsal RAW under the repository's ignored data/ so it never mixes with real keeps. A folder
# the operator applies must be one of their own, never one of the system's, never this work tree.
DAGGER_DATA_DIR_DEFAULT = Path("/mnt/archive/projects/biyivla_dagger")
DAGGER_DATA_DIR_SIM_DEFAULT = REPO_ROOT / "data" / "g7_dagger_sim_data"
DAGGER_DATA_DIR_MESSAGE = "请检查您输入的路径是否正确"
DAGGER_DATA_DIR_MIN_FREE_BYTES = 20 * 1000**3
DAGGER_DATA_DIR_SYSTEM = (
    "/",
    "/proc",
    "/sys",
    "/dev",
    "/run",
    "/boot",
    "/boot/efi",
    "/etc",
    "/usr",
    "/var",
    "/bin",
    "/sbin",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/libexec",
    "/opt",
    "/srv",
    "/root",
    "/home",
    "/tmp",
    "/mnt",
    "/media",
    "/snap",
)


def dagger_data_dir_store(settings: Settings) -> Path:
    """Where the page's last applied folder is remembered; the simulated console keeps its own."""
    name = "dagger_data_dir.sim.json" if settings.dagger_sim_socket else "dagger_data_dir.json"
    return REPO_ROOT / "data" / name


def resolve_dagger_data_dir(settings: Settings) -> Path:
    """The console's data dir: the --dagger-data-dir argument first; then what the page applied on
    an earlier run, remembered in data/ (which git ignores); then the default of this mode."""
    if settings.dagger_data_dir is not None:
        return Path(settings.dagger_data_dir)
    try:
        value = json.loads(dagger_data_dir_store(settings).read_text()).get("data_dir")
    except (OSError, ValueError):
        value = None
    if value:
        return Path(str(value))
    return DAGGER_DATA_DIR_SIM_DEFAULT if settings.dagger_sim_socket else DAGGER_DATA_DIR_DEFAULT


def persist_dagger_data_dir(settings: Settings, path: Path) -> None:
    store = dagger_data_dir_store(settings)
    store.parent.mkdir(parents=True, exist_ok=True)
    temporary = store.with_name(store.name + ".tmp")
    temporary.write_text(json.dumps({"data_dir": str(path)}, ensure_ascii=False) + "\n")
    temporary.replace(store)


def check_dagger_data_dir(path) -> str | None:
    """What a folder the operator applies must satisfy; ``None`` when it does. The four checks the
    runner repeats on the keep (absolute, existing, a directory, writable), plus two of the
    console's own: not this repository's work tree, and not one of the system's own locations."""
    if not path:
        return "没有给出保存目录"
    candidate = Path(str(path))
    if not candidate.is_absolute():
        return "不是绝对路径"
    resolved = candidate.resolve()
    if str(resolved) in DAGGER_DATA_DIR_SYSTEM:
        return "不能使用系统位置"
    if resolved.is_relative_to(REPO_ROOT.resolve()):
        return "不能在代码仓库的工作树里"
    if not candidate.exists():
        return "目录不存在"
    if not candidate.is_dir():
        return "不是目录"
    if not os.access(candidate, os.W_OK):
        return "目录不可写"
    return None


def discover_checkpoints(root: Path, model_family: str = "pi05") -> list[dict]:
    if model_catalog.model_family(model_family) == "g05":
        return model_catalog.discover_g05_checkpoints(root)
    root = root.resolve()
    entries = []
    for weights in root.rglob("model.safetensors"):
        directory = weights.parent.resolve()
        if not directory.is_relative_to(root) or not weights.resolve().is_relative_to(root):
            continue
        stats = directory / "assets" / "biyi_stage1" / "norm_stats.json"
        stat = weights.stat()
        ready = stats.is_file() and stats.resolve().is_relative_to(root) and stat.st_size > 0
        entries.append(
            {
                "id": str(directory.relative_to(root)),
                "name": directory.name,
                "group": str(directory.parent.relative_to(root)),
                "path": str(directory),
                "size_gb": round(stat.st_size / 1024**3, 2),
                "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "ready": ready,
                "reason": None if ready else "缺少有效权重或 assets/biyi_stage1/norm_stats.json",
                "model_family": "pi05",
                "compatible": True,
                "action_horizon": 50,
                "model_action_dim": 32,
            }
        )
    return sorted(entries, key=lambda item: item["modified"], reverse=True)


def resolve_checkpoint(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("请选择 checkpoint")
    root = root.resolve()
    directory = (root / value).resolve()
    if not directory.is_relative_to(root):
        raise ValueError("checkpoint 必须位于配置的 checkpoints 目录内")
    for item in (directory / "model.safetensors", directory / "assets/biyi_stage1/norm_stats.json"):
        if not item.is_file() or not item.resolve().is_relative_to(root) or item.stat().st_size == 0:
            raise ValueError(f"checkpoint 不完整或文件位于目录外：{item.name}")
    return directory


def integer(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} 必须是整数")
    try:
        result = int(value)
        if float(value) != result or not low <= result <= high:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} 必须是 {low}–{high} 的整数") from None
    return result


class EventLog:
    def __init__(self):
        self.lock = threading.Lock()
        self.lines: deque[dict] = deque(maxlen=800)
        self.sequence = 0

    def __call__(self, source: str, message: str) -> None:
        with self.lock:
            self.sequence += 1
            self.lines.append(
                {
                    "id": self.sequence,
                    "time": datetime.now(timezone.utc).isoformat(),
                    "source": source,
                    "message": str(message).rstrip()[-5000:],
                }
            )

    def after(self, cursor: int) -> list[dict]:
        with self.lock:
            return [dict(line) for line in self.lines if line["id"] > cursor]


class ManagedProcess:
    def __init__(self, name: str, log: EventLog):
        self.name = name
        self.log = log
        self.lock = threading.RLock()
        self.process: subprocess.Popen | None = None
        self.state = "stopped"
        self.error: str | None = None
        self.config: dict = {}
        self.emergency_ready = threading.Event()
        self.emergency: dict = {"requested": False, "phase": "idle", "snapshot": None, "error": None}
        # The client's own account of its device stop ([WEB-CONTROL] devices_stopped), once read.
        self.stop_report: dict | None = None
        self.on_exit: Callable[[], None] | None = None  # told once, after the client's exit was recorded

    @property
    def active(self) -> bool:
        with self.lock:
            return self.process is not None and self.process.poll() is None

    def stopped_by_report(self) -> bool:
        """Whether the client itself reported both devices stopped. Its exit alone says nothing
        about the hardware: a process can exit with a hand still holding its last target."""
        report = self.stop_report
        return bool(
            report is not None
            and report.get("hand") in ("ok", "not_connected")
            and report.get("arm") in ("ok", "not_connected")
            and not report.get("errors")
        )

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "state": self.state,
                "pid": self.process.pid if self.active else None,
                "error": self.error,
                "config": dict(self.config),
                "emergency": dict(self.emergency),
                "stop_report": dict(self.stop_report) if self.stop_report else None,
            }

    def start(self, command: list[str], config: dict, env: dict) -> None:
        with self.lock:
            if self.active:
                raise ValueError(f"{self.name} 进程已在运行")
            self.state = "starting"
            self.error = None
            self.config = dict(config)
            self.emergency_ready.clear()
            self.emergency = {"requested": False, "phase": "idle", "snapshot": None, "error": None}
            self.stop_report = None
            try:
                self.process = subprocess.Popen(
                    command,
                    cwd=config.get("working_directory", REPO_ROOT),
                    env=env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except Exception as exc:
                self.state = "error"
                self.error = str(exc)
                raise ValueError(f"无法启动 {self.name}：{exc}") from exc
            process = self.process
        self.log(self.name, f"进程已启动，PID={process.pid}")
        threading.Thread(target=self._read, args=(process,), daemon=True).start()

    def _read(self, process: subprocess.Popen) -> None:
        try:
            for line in process.stdout:
                self.log(self.name, line)
                with self.lock:
                    if self.process is not process:
                        continue
                    if "[WEB-CONTROL] emergency_ready" in line:
                        self.emergency_ready.set()
                    if "[WEB-CONTROL] devices_stopped " in line:
                        try:
                            self.stop_report = json.loads(line.partition("[WEB-CONTROL] devices_stopped ")[2])
                        except ValueError:
                            self.stop_report = {"hand": "unknown", "arm": "unknown", "errors": ["停机报告无法解析"]}
                    if self.emergency["requested"]:
                        if "[WEB-CONTROL] emergency_disarmed" in line:
                            self.emergency["phase"] = "disarmed"
                        elif "[WEB-CONTROL] emergency_saved " in line:
                            try:
                                saved = json.loads(line.partition("[WEB-CONTROL] emergency_saved ")[2])
                                self.emergency.update(
                                    phase="saved",
                                    snapshot=saved["path"],
                                    snapshot_complete=bool(saved["snapshot_complete"]),
                                    error="; ".join(saved.get("errors", [])) or None,
                                )
                            except (ValueError, KeyError, TypeError) as exc:
                                self.emergency.update(phase="failed", error=f"无法解析快照保存结果：{exc}")
                        elif "[WEB-CONTROL] emergency_save_failed " in line:
                            try:
                                failure = json.loads(line.partition("[WEB-CONTROL] emergency_save_failed ")[2])
                                self.emergency.update(phase="failed", error=f"快照保存失败：{failure['error']}")
                            except (ValueError, KeyError, TypeError):
                                self.emergency.update(phase="failed", error="快照保存失败，请查看日志")
                        elif "[WEB-CONTROL] emergency_ctrl_c" in line:
                            self.emergency["ctrl_c_requested"] = True
                    if self.state not in ("stopping", "emergency_stopping"):
                        if "[WEB-CONTROL] ready_to_enable" in line:
                            self.state = "awaiting_enable"
                        elif "[REAL] ARMED;" in line:
                            self.state = "running"
            code = process.wait()
            with self.lock:
                if self.process is process:
                    # "stopped" rests on the client's own stop report, never on its exit alone.
                    if code == 0 and self.stopped_by_report():
                        self.state, self.error = "stopped", None
                    else:
                        self.state = "error"
                        self.error = f"进程退出（code={code}），请查看运行日志"
                        if not self.stopped_by_report():
                            self.error = (
                                f"客户端已退出（code={code}），但没有报告手和手臂的停止结果："
                                "进程退出不等于设备已停，请核对 SG100 与 RM65 的状态并查看运行日志"
                            )
                    if self.emergency["requested"]:
                        if self.emergency["snapshot"] and self.emergency.get("ctrl_c_requested"):
                            self.emergency["phase"] = "complete"
                        else:
                            self.emergency["phase"] = "failed"
                            self.emergency["error"] = (
                                self.emergency["error"] or "客户端已退出，但未确认 JSON 保存后执行 Ctrl-C"
                            )
                        if code != 0 or self.emergency["error"]:
                            self.state = "error"
                            self.error = self.emergency["error"] or f"紧急停止客户端异常退出（code={code}）"
                    on_exit = self.on_exit
                else:
                    on_exit = None
            self.log(self.name, f"进程已退出，code={code}")
            if on_exit is not None:
                on_exit()
        finally:
            process.stdout.close()
            if process.stdin:
                process.stdin.close()

    def enable(self) -> None:
        with self.lock:
            if not self.active or self.state != "awaiting_enable":
                raise ValueError("真机尚未准备完成，不能开始执行")
            self.process.stdin.write("\n")
            self.process.stdin.flush()
            self.state = "enabling"
        self.log(self.name, "页面已触发原有 A-enable 顺序")

    def stop(self, *, wait: bool = False) -> None:
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None:
                self.state = "stopped"
                return
            emergency_inflight = bool(self.emergency["requested"])
            already_stopping = self.state in ("stopping", "emergency_stopping")
            if not emergency_inflight:
                self.state = "stopping"
            if not already_stopping and not emergency_inflight:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGINT)
                self.log(self.name, "已发送 Ctrl-C，等待原有退出流程释放设备")
        if wait:
            self._wait_stop(process)
        elif not already_stopping and not emergency_inflight:
            threading.Thread(target=self._wait_stop, args=(process,), daemon=True).start()

    def emergency_stop(self) -> None:
        with self.lock:
            if self.name != "robot" or not self.active:
                raise ValueError("没有正在运行的真机客户端")
            if self.emergency["requested"]:
                return
            if self.state == "stopping":
                raise ValueError("客户端已在退出，无法重新采集 D 时刻快照")
            self.state = "emergency_stopping"
            self.emergency.update(requested=True, phase="requested")
            process = self.process
        self.log(self.name, "紧急停止：请求 D 禁用 → 保存关节角 JSON → Ctrl-C")
        threading.Thread(target=self._request_emergency, args=(process,), daemon=True).start()

    def _request_emergency(self, process: subprocess.Popen) -> None:
        # Never send SIGUSR1 before the child has installed its handler: its
        # default disposition would kill the process without disarm/snapshot.
        while not self.emergency_ready.wait(0.05):
            if process.poll() is not None:
                return
        try:
            with self.lock:
                if self.process is not process or process.poll() is not None:
                    return
                os.kill(process.pid, signal.SIGUSR1)
            self._wait_stop(process)
        except OSError as exc:
            with self.lock:
                self.emergency.update(phase="failed", error=f"无法发送紧急停止请求：{exc}")
            self.log(self.name, self.emergency["error"])

    def _wait_stop(self, process: subprocess.Popen) -> None:
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            if self.name == "robot":
                self.log(self.name, "退出超过 30 秒，保留相机和模型供退出流程使用；请检查 SDK 日志")
                return
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)


class ControlApp:
    def __init__(self, settings: Settings, cameras: CameraHub | None = None):
        self.settings = settings
        self.log = EventLog()
        self.model = ManagedProcess("model", self.log)
        self.robot = ManagedProcess("robot", self.log)
        self.cameras = cameras or CameraHub(settings.avp_root, self.log)
        from scripts.biyi_web.dagger import DaggerClient

        # How this console may touch real devices follows how it was started. It never follows
        # whether a takeover client happens to exist: the live one appears with the first robot
        # client and must not turn the console into the simulated one.
        self.mode = "live" if settings.dagger_live else "sim" if settings.dagger_sim_socket else "plain"
        self.dagger: DaggerClient | None = DaggerClient(settings.dagger_sim_socket) if self.mode == "sim" else None
        # The takeover's review, as the last status reply carried it: the media directory the frame
        # route serves from, and what the page is told when the client left with a recording still
        # waiting for its operator. ``dagger_private_dir`` is the per-run directory this console
        # made for the live client's recordings.
        self.dagger_private_dir: Path | None = None
        self.dagger_review_media: Path | None = None
        self.dagger_review_last: dict | None = None
        self.dagger_review_orphan: dict | None = None
        self.dagger_delete_episodes_on_stop = False
        # Where kept DAgger data lands: the argument, else what the page applied on an earlier run,
        # else the default of this mode. A console with a takeover in it makes sure the folder is
        # there; one without never touches the disk for it.
        self.dagger_data_dir = resolve_dagger_data_dir(settings)
        self._kept_logged: str | None = None
        if settings.dagger_live or settings.dagger_sim_socket:
            try:
                created = not self.dagger_data_dir.exists()
                self.dagger_data_dir.mkdir(parents=True, exist_ok=True)
                if created:
                    self.log("system", f"DAgger 数据保存目录已创建：{self.dagger_data_dir}")
            except OSError as exc:
                self.log("system", f"DAgger 数据保存目录暂不可用（{exc}）；保留数据前请先修改保存位置")
        self.robot.on_exit = self._robot_exited
        self.handoff = "idle"
        self.mutation_lock = threading.RLock()
        self.inference_lock = threading.Lock()
        self.inference: dict = {"state": "idle", "result": None, "error": None}
        self.token = secrets.token_urlsafe(32)
        self.closing = threading.Event()
        self.log("system", "控制台已启动，尚未加载模型或连接硬件")

    def environment(self, family: str = "pi05") -> dict:
        env = dict(os.environ)
        roots = [str(REPO_ROOT)]
        if family == "g05":
            roots.append(str((self.settings.g05_root / "src").resolve()))
        env["PYTHONPATH"] = os.pathsep.join(
            [*roots, str(REPO_ROOT / "src"), str(CLIENT_ROOT), env.get("PYTHONPATH", "")]
        )
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        return env

    def snapshot(self) -> dict:
        with self.inference_lock:
            inference = dict(self.inference)
        return {
            "model": self.model.snapshot(),
            "robot": self.robot.snapshot(),
            "cameras": self.cameras.snapshot(),
            "handoff": self.handoff,
            "dagger": self.dagger_snapshot(),
            "inference": inference,
            "settings": {
                "checkpoint_root": str(self.settings.checkpoint_root.resolve()),
                "policy_python": self.settings.policy_python,
                "robot_python": self.settings.robot_python,
                "policy_port": self.settings.policy_port,
                "emergency_snapshot_dir": str(self.settings.emergency_snapshot_dir.resolve()),
            },
            "control_token": self.token,
            "models": model_catalog.model_descriptions(self.settings),
        }

    def _dagger_disabled_reason(self) -> str:
        if self.mode == "live":
            return "G7 手部接管随真机客户端启用：请先启动真机客户端"
        return "G7 手部接管未启用：控制台需以 --dagger-live 或 --dagger-sim-socket 启动"

    def _robot_exited(self) -> None:
        """The robot client is gone, and with it its takeover runner: the reference goes with it.
        A recording still waiting for its operator is not archived and not lost: where it lies and
        how it is written as a RAW episode after the fact is logged and told to the page."""
        if self.mode == "live":
            self._delete_episodes_confirmed_on_stop()
            self._note_orphan_review()
            self.dagger = None
            self.dagger_review_media = None

    def _delete_episodes_confirmed_on_stop(self) -> None:
        """The page's stop was confirmed while a takeover was still recording: this run's episodes
        go with the client. A directory that will not go is logged and left, never an error."""
        if not self.dagger_delete_episodes_on_stop or not self.dagger_private_dir:
            return
        episodes = self.dagger_private_dir / "episodes"
        try:
            shutil.rmtree(episodes)
            self.log("system", f"已按页面确认删除本次运行的接管录制：{episodes}")
        except OSError as exc:
            self.log("system", f"本次运行的接管录制删除失败（保留原样）：{exc}")
        self.dagger_delete_episodes_on_stop = False

    def _note_orphan_review(self) -> None:
        review = self.dagger_review_last
        if review is None or review.get("decision") is not None:
            self.dagger_review_orphan = None if review is None else self.dagger_review_orphan
            return
        recording = Path(review["media_dir"]).parent
        raw_root = self.dagger_private_dir / "episodes" / "raw"
        self.dagger_review_orphan = {
            "recording": str(recording),
            "raw_root": str(raw_root),
            "command": f"python -m scripts.biyi_real.dagger_raw {recording} --raw-root {raw_root}",
            "state": review.get("state"),
            "frames": review.get("frames"),
        }
        self.log(
            "system",
            f"真机客户端已退出，仍有一条未处理的接管录制（{review.get('frames')} 帧，{review.get('state')}）："
            f"{recording}。事后归档：{self.dagger_review_orphan['command']}",
        )

    def _live_dagger(self):
        """The takeover client of the running robot client; none while no robot client runs.

        A live runner makes its socket while starting up and removes it when it exits, so a client
        outlives its usefulness exactly as long as the process it belongs to."""
        if self.dagger is not None and not self.robot.active:
            self.dagger = None
        return self.dagger

    def dagger_snapshot(self):
        client = self.dagger if self.mode == "sim" else self._live_dagger()
        if client is None:
            view = {"available": False, "live_ready": False, "error": self._dagger_disabled_reason()}
            if self.dagger_review_orphan is not None:
                view["review_orphan"] = self.dagger_review_orphan
            return self._with_data_dir(view)
        try:
            view = dict(client.request("status"), available=True)
        except (OSError, ValueError) as exc:
            return self._with_data_dir(
                {"available": False, "live_ready": False, "error": self._dagger_unavailable(exc)}
            )
        # While a recording waits for its operator, the frame route may serve exactly its media
        # directory -- the one the runner named -- and nothing else.
        review = view.get("review")
        if review is not None and review.get("decision") is None and review.get("media_dir"):
            self.dagger_review_media = Path(review["media_dir"])
            self.dagger_review_last = review
        else:
            self.dagger_review_media = None
            if review is None or review.get("decision") is not None:
                self.dagger_review_last = review
        if (
            review is not None
            and review.get("decision") == "kept"
            and review.get("raw_episode") not in (None, self._kept_logged)
        ):
            self._kept_logged = review.get("raw_episode")
            self.log("system", f"DAgger 数据已保留：{self._kept_logged}")
        return self._with_data_dir(view)

    def _with_data_dir(self, view: dict) -> dict:
        """What the page knows of the save location beside the runner's own reply: the folder, which
        episode number the next keep takes in it, and how much room is left -- a warning word when
        that is short, never a refusal."""
        view["data_dir"] = str(self.dagger_data_dir)
        view["data_dir_next_episode"] = self.dagger_next_episode_index()
        free, warning = self.data_dir_free_space(self.dagger_data_dir)
        view["data_dir_free_bytes"] = free
        view["data_dir_warning"] = warning
        return view

    def dagger_next_episode_index(self) -> int:
        try:
            from sg100_teleop.data_collection.vla_raw_schema import scan_next_episode_index
        except ImportError:
            return 0
        try:
            return scan_next_episode_index(Path(self.dagger_data_dir) / "raw")
        except OSError:
            return 0

    def data_dir_free_space(self, path: Path) -> tuple[int, str | None]:
        try:
            info = os.statvfs(path)
        except OSError:
            return 0, None
        free = info.f_bavail * info.f_frsize
        if free < DAGGER_DATA_DIR_MIN_FREE_BYTES:
            return free, f"目标磁盘剩余空间不足 20 GB：当前剩余 {free / 1000**3:.1f} GB"
        return free, None

    def apply_dagger_data_dir(self, payload: dict) -> dict:
        """The operator's folder for kept DAgger data: checked here, applied, and remembered for the
        next start. Nothing is created on an apply -- a new folder is made in the picker -- and the
        previous folder stands whenever a check fails. The runner checks the folder again on the
        keep, so a folder broken mid-run refuses the keep, not the recording."""
        reason = check_dagger_data_dir(payload.get("path"))
        if reason is not None:
            raise ValueError(f"{DAGGER_DATA_DIR_MESSAGE}（{reason}）")
        path = Path(str(payload["path"]))
        persist_dagger_data_dir(self.settings, path)
        self.dagger_data_dir = path
        free, warning = self.data_dir_free_space(path)
        self.log("system", f"DAgger 数据保存位置已设为 {path}" + (f"；{warning}" if warning else ""))
        return {"ok": True, "data_dir": str(path), "free_bytes": free, "warning": warning}

    def browse_dagger_data_dir(self, path: str | None = None) -> dict:
        """The picker's listing: the nearest existing ancestor of what was asked -- a folder typed
        but not yet created starts at the closest one that is there -- and the subfolders under it,
        names only. No file contents ever cross this boundary."""
        candidate = Path(str(path)) if path and str(path).strip() else self.dagger_data_dir
        current = candidate if candidate.is_absolute() else self.dagger_data_dir
        while not current.exists() and current.parent != current:
            current = current.parent
        directories: list[str] = []
        if current.is_dir():
            try:
                directories = sorted(entry.name for entry in current.iterdir() if entry.is_dir())
            except OSError:
                directories = []
        parent = None if current.parent == current else str(current.parent)
        return {"path": str(current), "parent": parent, "directories": directories}

    def create_dagger_data_dir(self, payload: dict) -> dict:
        """A new folder the picker makes, inside a parent that passed the same checks."""
        parent, name = payload.get("parent"), str(payload.get("name") or "").strip()
        reason = check_dagger_data_dir(parent)
        if reason is not None:
            raise ValueError(f"{DAGGER_DATA_DIR_MESSAGE}（{reason}）")
        if not name or "/" in name or name in {".", ".."} or name.startswith("."):
            raise ValueError(f"{DAGGER_DATA_DIR_MESSAGE}（文件夹名不合适）")
        try:
            (Path(parent) / name).mkdir()
        except OSError as exc:
            raise ValueError(f"{DAGGER_DATA_DIR_MESSAGE}（无法创建：{exc.strerror or exc}）") from None
        return self.browse_dagger_data_dir(str(Path(parent) / name))

    def _dagger_unavailable(self, exc) -> str:
        # A live runner makes its socket while starting up and removes it when it exits.
        return f"真机客户端的接管通道不可用：{exc.strerror or exc}" if self.mode == "live" else str(exc)

    def _check_model_choice(self, payload: dict) -> str:
        loaded = self.model.config.get("model_family", "pi05")
        selected = model_catalog.model_family(payload.get("model_family", loaded))
        if selected != loaded:
            raise ValueError(f"当前服务运行的是 {loaded}，请先停止后加载所选的 {selected}")
        return loaded

    def start_model(self, payload: dict) -> None:
        with self.mutation_lock:
            if self.robot.active or self.model.active:
                raise ValueError("请先停止真机和当前模型，再加载 checkpoint")
            family = model_catalog.model_family(payload.get("model_family", "pi05"))
            root = model_catalog.checkpoint_root(self.settings, family)
            if family == "pi05":
                checkpoint = resolve_checkpoint(root, payload.get("checkpoint"))
                details = {"action_horizon": 50, "model_action_dim": 32}
            else:
                checkpoint, details = model_catalog.resolve_g05_checkpoint(root, payload.get("checkpoint"))
            executable = model_catalog.policy_python(self.settings, family)
            if not Path(executable).is_file():
                raise ValueError(
                    f"{family} 的 Python 环境不存在：{executable}；请使用 --{family if family == 'g05' else 'policy'}-python 指定环境"
                )
            mode = payload.get("mode", "standard")
            if mode not in ("standard", "rtc"):
                raise ValueError("推理模式必须是 standard 或 rtc")
            device = str(payload.get("device", "cuda:0"))
            if not re.fullmatch(r"cpu|cuda(?::\d+)?", device):
                raise ValueError("device 必须是 cpu、cuda 或 cuda:N")
            steps = integer(payload.get("num_steps", 4 if family == "g05" else 10), "采样步数", 1, 100)
            seed = integer(payload.get("seed", 0), "随机种子", 0, 2**32 - 1)
            with socket.socket() as probe:
                try:
                    probe.bind(("127.0.0.1", self.settings.policy_port))
                except OSError:
                    raise ValueError(f"推理端口 {self.settings.policy_port} 已被占用，请停止已有服务") from None
            module = "scripts.biyi.infer_pi05_rtc" if mode == "rtc" else "scripts.biyi.infer_pi05"
            config = {
                "model_family": family,
                "checkpoint": str(checkpoint.relative_to(root)),
                "checkpoint_root": str(root),
                "mode": mode,
                "device": device,
                "num_steps": steps,
                "seed": seed,
                "action_horizon": details["action_horizon"],
                "model_action_dim": details["model_action_dim"],
                "resize_images": family == "pi05",
            }
            command = [
                executable,
                "-u",
                "-m",
                module,
                "--checkpoint-dir",
                str(checkpoint),
                "--device",
                device,
                "--host",
                "127.0.0.1",
                "--port",
                str(self.settings.policy_port),
                "--num-steps",
                str(steps),
                "--seed",
                str(seed),
            ]
            if family == "g05":
                config["working_directory"] = str(self.settings.g05_root.resolve())
                command = [
                    executable,
                    "-u",
                    "-m",
                    "scripts.biyi_web.serve_g05",
                    "--g05-root",
                    str(self.settings.g05_root.resolve()),
                    "--checkpoint",
                    str(checkpoint),
                    "--mode",
                    mode,
                    "--device",
                    device,
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.settings.policy_port),
                    "--num-steps",
                    str(steps),
                    "--seed",
                    str(seed),
                ]
            if family == "pi05" and self.settings.policy_grasp_mode is not None:
                # The operator's declared expectation, forwarded by the server so that the robot
                # client checks it against a trusted mode source when one stands, and starts the
                # takeover on it when none does. It is not a trusted reading itself.
                config.update(declared_grasp_mode=self.settings.policy_grasp_mode)
                command += ["--declared-grasp-mode", self.settings.policy_grasp_mode]
            if mode == "rtc" and family == "pi05":
                schedule = payload.get("schedule", "exp")
                if schedule not in ("exp", "linear", "ones", "zeros"):
                    raise ValueError("无效的 RTC attention schedule")
                weight = float(payload.get("guidance_weight", 5.0))
                if not math.isfinite(weight) or not 0 < weight <= 100:
                    raise ValueError("RTC guidance weight 必须大于 0 且不超过 100")
                config.update(schedule=schedule, guidance_weight=weight)
                command.extend(["--prefix-attention-schedule", schedule, "--max-guidance-weight", str(weight)])
            with self.inference_lock:
                if self.inference["state"] == "running":
                    raise ValueError("请等待当前单次推理完成")
                self.inference = {"state": "idle", "result": None, "error": None}
            self.model.start(command, config, self.environment(family))
            threading.Thread(target=self._watch_model, args=(self.model.process,), daemon=True).start()

    def _watch_model(self, process: subprocess.Popen) -> None:
        while process.poll() is None and not self.closing.is_set():
            if self.model.state != "starting":
                return
            try:
                with urlopen(f"http://127.0.0.1:{self.settings.policy_port}/healthz", timeout=1) as response:
                    ready = response.status == 200
                if ready:
                    with self.model.lock:
                        if self.model.process is process and process.poll() is None and self.model.state == "starting":
                            self.model.state = "running"
                            self.log("model", "checkpoint 已加载，WebSocket 推理服务就绪")
                    return
            except (OSError, TimeoutError):
                pass
            self.closing.wait(1)

    def start_robot(self, payload: dict) -> None:
        with self.mutation_lock:
            if self.model.state != "running" or not self.model.active:
                raise ValueError("请先加载 checkpoint 并等待模型就绪")
            family = self._check_model_choice(payload)
            if self.robot.active:
                raise ValueError("真机客户端已启动")
            with self.inference_lock:
                if self.inference["state"] == "running":
                    raise ValueError("请等待当前单次推理完成")
            for key in ("head", "wrist"):
                self.cameras.frame(key)
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt or len(prompt) > 4000:
                raise ValueError("请输入 1–4000 字符的任务指令")
            arm_ip = str(payload.get("arm_ip", "192.168.1.18"))
            try:
                ipaddress.IPv4Address(arm_ip)
            except ipaddress.AddressValueError:
                raise ValueError("请输入有效的机械臂 IPv4 地址") from None
            arm_port = integer(payload.get("arm_port", 8080), "机械臂端口", 1, 65535)
            hand_port = str(payload.get("hand_port", "/dev/ttyUSB0"))
            if not re.fullmatch(r"/dev/[a-zA-Z0-9_./-]+", hand_port) or ".." in hand_port:
                raise ValueError("手部串口必须是 /dev/ 下的设备路径")
            action_horizon = int(self.model.config.get("action_horizon", 50))
            horizon = integer(payload.get("open_loop_horizon", 8), "执行窗口", 1, action_horizon - 1)
            if family == "g05" and self.model.config.get("mode") == "rtc":
                horizon = 1
            max_steps = integer(payload.get("max_control_steps", 0), "最大执行 tick", 0, 10_000_000)
            requested_hold = payload.get("hand_hold", False)
            if not isinstance(requested_hold, bool):
                raise ValueError("Grasp hold 必须为布尔值")
            hand_hold = family == "pi05" and requested_hold
            # The grasp mode a takeover starts in, chosen on the page for this task. The console's own
            # --dagger-mode stands when the page names none; with neither, and no --policy-grasp-mode for
            # the policy server to forward, the client would have no mode to start a takeover in, so it
            # is not started: the choice is asked for here, while the task is prepared, and never later
            # in the control loop.
            dagger_mode = payload.get("dagger_mode") or None
            if dagger_mode is not None and (not isinstance(dagger_mode, str) or dagger_mode not in DAGGER_MODE_KEYS):
                raise ValueError("G7 接管模式必须是 1、2、3、5、6 之一")
            if self.settings.dagger_mode is not None:
                dagger_mode = self.settings.dagger_mode
            if self.settings.dagger_live and dagger_mode is None and self.settings.policy_grasp_mode is None:
                raise ValueError(
                    "G7 手部接管需要一个起始抓握模式：请在页面的“G7 接管模式”里选择（1 自由、2 全握、3 三指、"
                    "5 捏取——电机任务、6 双指；AVP 抓握形态，不是 SG100 的 MODE7），或以 --dagger-mode / "
                    "--policy-grasp-mode 启动控制台"
                )
            serials = self.cameras.snapshot()["serials"]
            config = {
                "prompt": prompt,
                "arm_ip": arm_ip,
                "arm_port": arm_port,
                "hand_port": hand_port,
                "hand_hold": hand_hold,
                "open_loop_horizon": horizon,
                "max_control_steps": max_steps,
                "model_family": family,
                "action_horizon": action_horizon,
            }
            if self.settings.dagger_live:
                config["dagger_mode"] = dagger_mode
            command = [
                self.settings.robot_python,
                "-u",
                "-m",
                "scripts.biyi_real.run_pi05_real",
                "--server-host",
                "127.0.0.1",
                "--server-port",
                str(self.settings.policy_port),
                "--avp-root",
                str(self.settings.avp_root),
                "--head-serial",
                serials["head"],
                "--wrist-serial",
                serials["wrist"],
                "--camera-url",
                f"http://127.0.0.1:{self.settings.port}",
                "--emergency-snapshot-dir",
                str(self.settings.emergency_snapshot_dir.resolve()),
                "--prompt",
                prompt,
                "--arm-ip",
                arm_ip,
                "--arm-port",
                str(arm_port),
                "--hand-hold" if hand_hold else "--no-hand-hold",
                "--hand-port",
                hand_port,
                "--open-loop-horizon",
                str(horizon),
                "--max-control-steps",
                str(max_steps),
            ]
            if self.settings.dagger_live:
                command += self._dagger_arguments(dagger_mode)
            if self.settings.station_lock:
                command.append("--station-lock")
            try:
                self.robot.start(command, config, self.environment())
            except BaseException:
                # Nothing runs: the takeover channel prepared for the client goes with the client that
                # never was, as it does with one that exits.
                self._robot_exited()
                raise

    def _dagger_arguments(self, mode: str | None = None) -> list[str]:
        """The live takeover travels inside the real runner, in a private directory made per run.

        ``mode`` is the grasp mode a takeover starts in when no trusted source gives one: what the page
        chose for this task. Called without one, it is the console's own ``--dagger-mode``; with neither,
        no mode is passed and the client takes the one the policy server forwards of the console's
        ``--policy-grasp-mode``, or asks for one where it has a terminal.
        """
        settings = self.settings
        if mode is None:
            mode = settings.dagger_mode
        if mode is not None and mode not in DAGGER_MODE_KEYS:
            raise ValueError("G7 接管模式必须是 1、2、3、5、6 之一")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        private = settings.dagger_raw_dir / stamp
        private.mkdir(parents=True, mode=0o700)
        private.parent.chmod(0o700)
        from scripts.biyi_web.dagger import DaggerClient

        self.dagger = DaggerClient(private / "runner.sock", live=True)
        # A new client brings its own private directory; the review of a run before it has been
        # decided, and the orphan note of a client that left one, are not this client's.
        self.dagger_private_dir = private
        self.dagger_review_media = None
        self.dagger_review_last = None
        self.dagger_review_orphan = None
        self.dagger_delete_episodes_on_stop = False
        self.log("system", f"G7 手部接管已随真机客户端启用；录制目录 {private}")
        arguments = [
            "--g7-dagger",
            "--glove-port",
            str(settings.glove_port),
            "--dagger-socket",
            str(private / "runner.sock"),
            "--dagger-raw",
            str(private / "episodes"),
        ]
        if settings.closure_source is not None:
            arguments += ["--closure-source", settings.closure_source]
        if settings.closure_source == "aperture":
            arguments += [
                "--aperture-neutral-mm",
                str(settings.aperture_neutral_mm),
                "--aperture-active-mm",
                str(settings.aperture_active_mm),
            ]
        if settings.closure_evidence is not None:
            arguments += ["--closure-evidence", str(settings.closure_evidence)]
        if mode is not None:
            arguments += ["--dagger-mode", mode]
        if settings.glove_sdk_dir is not None:
            arguments += ["--glove-sdk-dir", str(settings.glove_sdk_dir)]
        return arguments

    def infer_once(self, payload: dict) -> None:
        from openpi_client import image_tools

        with self.mutation_lock:
            if self.model.state != "running" or not self.model.active:
                raise ValueError("请先加载模型")
            family = self._check_model_choice(payload)
            if self.robot.active:
                raise ValueError("真机客户端运行期间，请通过真机日志查看推理结果")
            prompt = str(payload.get("prompt", "")).strip()
            if not prompt or len(prompt) > 4000:
                raise ValueError("请输入有效的任务指令")
            state = np.asarray(payload.get("state"), dtype=np.float32)
            if state.shape != (17,) or not np.all(np.isfinite(state)):
                raise ValueError("state 必须包含 17 个有限弧度值：6 个机械臂关节 + 11 个手部关节")
            now = time.monotonic_ns()
            frames = {key: self.cameras.frame(key, now) for key in ("head", "wrist")}
            observation = {
                "state": state,
                "images": {
                    key: image_tools.resize_with_pad(frame.color_rgb, 224, 224)
                    if family == "pi05"
                    else frame.color_rgb.copy()
                    for key, frame in frames.items()
                },
                "prompt": prompt,
            }
            with self.inference_lock:
                if self.inference["state"] == "running":
                    raise ValueError("单次推理正在进行")
                self.inference = {"state": "running", "result": None, "error": None}
            threading.Thread(target=self._infer, args=(observation, frames), daemon=True).start()

    def _infer(self, observation: dict, frames: dict) -> None:
        try:
            from openpi_client import msgpack_numpy
            from websockets.sync.client import connect

            started = time.monotonic()
            with connect(
                f"ws://127.0.0.1:{self.settings.policy_port}",
                compression=None,
                max_size=None,
                open_timeout=10,
                close_timeout=3,
            ) as connection:
                metadata = msgpack_numpy.unpackb(connection.recv(timeout=10))
                configured_family = self.model.config.get("model_family", "pi05")
                if metadata.get("model_family", configured_family) != configured_family:
                    raise RuntimeError("WebSocket 服务模型与页面加载的模型不一致")
                connection.send(msgpack_numpy.packb(observation))
                response = connection.recv(timeout=180)
            if isinstance(response, str):
                raise RuntimeError(response)
            response = msgpack_numpy.unpackb(response)
            actions = np.asarray(response.get("actions"), dtype=np.float64)
            horizon = int(metadata.get("action_horizon", self.model.config.get("action_horizon", 50)))
            if actions.shape != (horizon, 17) or not np.all(np.isfinite(actions)):
                raise RuntimeError(f"模型返回的动作不是有效的 [{horizon},17] 数组")
            result = {
                "actions": actions.tolist(),
                "latency_ms": round((time.monotonic() - started) * 1000, 1),
                "server_timing": response.get("server_timing", {}),
                "policy_timing": response.get("policy_timing", {}),
                "mode": metadata.get("inference_mode", "rtc" if metadata.get("rtc") else "standard"),
                "model_family": configured_family,
                "action_horizon": horizon,
                "rtc_prefix": False,
                "frame_numbers": {key: frame.frame_number for key, frame in frames.items()},
            }
            with self.inference_lock:
                self.inference = {"state": "done", "result": result, "error": None}
            self.log(
                "inference",
                f"{configured_family} 单次推理完成：[{horizon},17]，{result['latency_ms']} ms；未向真机发送动作",
            )
        except Exception as exc:
            with self.inference_lock:
                self.inference = {"state": "error", "result": None, "error": str(exc)}
            self.log("inference", f"单次推理失败：{exc}")

    def _drain_for_handoff(self):
        try:
            self.robot.stop(wait=True)
            if self.robot.active:
                raise RuntimeError("真机客户端仍在运行")
            self.cameras.stop()
            self.model.stop(wait=True)
        finally:
            self.handoff = "recovery_required"
            self.log("system", "交权入口已锁定；缺少真机停稳和设备释放的独立验据")

    def mutate(self, route: str, payload: dict) -> dict:
        with self.mutation_lock:
            if self.closing.is_set():
                raise ValueError("控制台正在退出")
            if route == "/api/evaluations":
                saved = save_evaluation(self.settings.evaluation_dir, payload)
                self.log(
                    "evaluation", f"评估已保存：{saved['path']}；步骤成功率 {saved['record']['success_rate_percent']}%"
                )
                return saved
            if route == "/api/dagger/data-dir":
                return self.apply_dagger_data_dir(payload)
            if route == "/api/dagger/data-dir/create":
                return self.create_dagger_data_dir(payload)
            if route.startswith("/api/dagger/"):
                if self.mode == "plain":
                    raise ValueError(self._dagger_disabled_reason())
                op = route.removeprefix("/api/dagger/")
                if op not in ("start", "done", "key", "finish", "keep", "discard"):
                    raise ValueError("未知 DAgger 操作")
                client = self.dagger if self.mode == "sim" else self._live_dagger()
                if client is None:
                    raise ValueError(self._dagger_disabled_reason())
                if op == "keep":
                    # Where this keep lands: the folder as the console has it now -- the operator
                    # may have changed it while the client runs. The runner checks it for itself.
                    payload = dict(payload, data_dir=str(self.dagger_data_dir))
                try:
                    return client.request(op, payload)
                except OSError as exc:
                    if not client.live:
                        raise
                    raise ValueError(self._dagger_unavailable(exc)) from None
            if self.mode == "live":
                client = self._live_dagger()
                if route == "/api/robot/stop":
                    # The runner latches and ends its loop; the client's cleanup then stops the devices.
                    if payload.get("delete_episode"):
                        self.dagger_delete_episodes_on_stop = True
                    if client is not None:
                        with contextlib.suppress(OSError, ValueError):
                            client.request("stop")
                    self.robot.stop()
                    return {"ok": True}
                if route == "/api/robot/emergency-stop":
                    # The real emergency path acts on the hardware; the runner is latched after it.
                    self.robot.emergency_stop()
                    if client is not None:
                        with contextlib.suppress(OSError, ValueError):
                            client.request("emergency-stop")
                    return {"ok": True}
            if self.mode == "sim":
                # The simulated console keeps real devices and models closed.
                if route in ("/api/robot/stop", "/api/robot/emergency-stop"):
                    return self.dagger.request(route.rsplit("/", 1)[-1])
                if route in {
                    "/api/model/start",
                    "/api/cameras/start",
                    "/api/robot/prepare",
                    "/api/robot/enable",
                    "/api/robot/handoff",
                    "/api/inference",
                }:
                    raise ValueError("G7 模拟控制台禁止启动真实设备或模型")
            if self.handoff != "idle" and route in {
                "/api/model/start",
                "/api/cameras/start",
                "/api/robot/prepare",
                "/api/robot/enable",
                "/api/inference",
            }:
                raise ValueError("交权期间禁止重新启动或使能")
            if route == "/api/robot/handoff":
                if self.handoff != "idle" or self.robot.state not in ("running", "awaiting_enable"):
                    raise ValueError("当前状态无法交权")
                self.handoff = "draining"
                threading.Thread(target=self._drain_for_handoff, daemon=True).start()
            elif route == "/api/model/start":
                self.start_model(payload)
            elif route == "/api/model/stop":
                self._check_model_choice(payload)
                if self.robot.active:
                    raise ValueError("请先停止真机并等待客户端退出，再停止模型")
                with self.inference_lock:
                    if self.inference["state"] == "running":
                        raise ValueError("请等待单次推理完成")
                self.model.stop()
            elif route == "/api/cameras/start":
                if self.robot.active:
                    raise ValueError("真机运行期间不能更换相机")
                self.cameras.start(str(payload.get("head_serial", "")), str(payload.get("wrist_serial", "")))
            elif route == "/api/cameras/stop":
                if self.robot.active:
                    raise ValueError("请先停止真机并等待退出，再释放相机")
                with self.inference_lock:
                    if self.inference["state"] == "running":
                        raise ValueError("请等待单次推理完成")
                self.cameras.stop()
            elif route == "/api/robot/prepare":
                self.start_robot(payload)
            elif route == "/api/robot/enable":
                self._check_model_choice(payload)
                if self.model.state != "running" or not self.model.active:
                    raise ValueError("模型服务不可用，请停止真机后重新加载")
                for key in ("head", "wrist"):
                    self.cameras.frame(key)
                self.robot.enable()
            elif route == "/api/robot/stop":
                self.robot.stop()
            elif route == "/api/robot/emergency-stop":
                self.robot.emergency_stop()
            elif route == "/api/inference":
                self.infer_once(payload)
            else:
                raise ValueError("未知操作")
        return {"ok": True}

    def close(self) -> None:
        self.closing.set()
        self.robot.stop(wait=True)
        # SDK teardown may take longer than the normal stop timeout. Keep the
        # loopback frame service and both dependencies alive until it finishes.
        while self.robot.active:
            time.sleep(0.25)
        self.cameras.stop()
        self.model.stop(wait=True)


class ControlServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple, app: ControlApp):
        self.app = app
        super().__init__(address, RequestHandler)


class RequestHandler(BaseHTTPRequestHandler):
    server: ControlServer
    protocol_version = "HTTP/1.1"

    def log_message(self, *_: Any) -> None:
        pass

    def _host_allowed(self) -> bool:
        host = urlsplit("//" + self.headers.get("Host", "")).hostname
        if host in ("localhost", self.server.app.settings.host):
            return True
        try:
            return ipaddress.ip_address(host).is_loopback or (
                self.server.app.settings.host == "0.0.0.0" and bool(ipaddress.ip_address(host))
            )
        except (ValueError, TypeError):
            return False

    def _send(self, body: bytes, content_type: str, status: int = 200, headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for key, value in (headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: dict | list, status: int = 200) -> None:
        self._send(
            json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json; charset=utf-8", status
        )

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler callback name.
        if not self._host_allowed():
            self._json({"error": "Host 不允许"}, 403)
            return
        app = self.server.app
        parsed = urlsplit(self.path)
        path = parsed.path
        try:
            if path == "/api/state":
                self._json(app.snapshot())
            elif path == "/api/models":
                self._json({"models": model_catalog.model_descriptions(app.settings)})
            elif path == "/api/checkpoints":
                family = model_catalog.model_family(parse_qs(parsed.query).get("model_family", ["pi05"])[0])
                root = model_catalog.checkpoint_root(app.settings, family)
                self._json(
                    {
                        "model_family": family,
                        "checkpoint_root": str(root),
                        "checkpoints": discover_checkpoints(root, family),
                    }
                )
            elif path == "/api/devices":
                self._json({"devices": app.cameras.devices()})
            elif path == "/api/logs":
                cursor = int(parse_qs(parsed.query).get("after", ["0"])[0])
                self._json({"logs": app.log.after(cursor)})
            elif path == "/api/evaluations/config":
                config = app.model.snapshot()["config"]
                self._json(
                    {
                        "steps": EVALUATION_STEPS,
                        "directory": str(app.settings.evaluation_dir.resolve()),
                        "context": {key: config.get(key, "") for key in ("model_family", "checkpoint", "mode")},
                    }
                )
            elif path.startswith("/api/evaluations/"):
                saved = evaluation_file(app.settings.evaluation_dir, path.removeprefix("/api/evaluations/"))
                self._send(
                    saved.read_bytes(),
                    "application/json; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{saved.name}"'},
                )
            elif path == "/api/robot/emergency-snapshot":
                saved = app.robot.snapshot()["emergency"].get("snapshot")
                if not saved:
                    raise ValueError("没有已保存的紧急停止快照")
                root = app.settings.emergency_snapshot_dir.resolve()
                snapshot = Path(saved).resolve()
                if not snapshot.is_relative_to(root) or snapshot.suffix != ".json":
                    raise ValueError("快照路径无效")
                if snapshot.stat().st_size > 1_000_000:
                    raise ValueError("快照超出大小限制")
                self._send(
                    snapshot.read_bytes(),
                    "application/json; charset=utf-8",
                    headers={
                        "Content-Disposition": f'attachment; filename="{snapshot.name}"',
                    },
                )
            elif path == "/api/dagger/data-dir/browse":
                self._json(app.browse_dagger_data_dir(parse_qs(parsed.query).get("path", [None])[0]))
            elif path.startswith("/api/dagger/review/"):
                self._dagger_review_frame(path)
            elif path.startswith("/api/cameras/raw/"):
                key = path.rsplit("/", 1)[-1]
                before = parse_qs(parsed.query).get("before_ns", [None])[0]
                frame = app.cameras.frame(key, int(before) if before is not None else None)
                output = BytesIO()
                np.save(output, frame.color_rgb, allow_pickle=False)
                self._send(
                    output.getvalue(),
                    "application/octet-stream",
                    headers=self._frame_headers(frame, app.cameras.serials.get(key, "")),
                )
            elif path in ("/stream/head.mjpg", "/stream/wrist.mjpg"):
                self._stream(path.split("/")[-1].split(".")[0])
            elif path in (
                "/",
                "/index.html",
                "/app.js",
                "/style.css",
                "/evaluation",
                "/evaluation.html",
                "/evaluation.js",
                "/evaluation.css",
            ):
                name = {"/": "index.html", "/evaluation": "evaluation.html"}.get(path, path[1:])
                content_type = {"html": "text/html", "js": "text/javascript", "css": "text/css"}[
                    name.rsplit(".", 1)[-1]
                ]
                self._send((STATIC_ROOT / name).read_bytes(), content_type + "; charset=utf-8")
            elif path == "/company-logo.png":
                self._send((STATIC_ROOT / "company-logo.png").read_bytes(), "image/png")
            elif path in ("/company-icon.svg", "/favicon.ico"):
                self._send((STATIC_ROOT / "company-icon.svg").read_bytes(), "image/svg+xml")
            else:
                self._json({"error": "未找到"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            self._json({"error": str(exc)}, 400)

    REVIEW_FRAME_MAX_BYTES = 12_000_000  # a recorded JPEG frame; far above one, far below a video
    REVIEW_ROLES = ("head", "right_wrist")

    def _dagger_review_frame(self, path: str) -> None:
        """One recorded frame of the takeover under review: ``<role>/<index>.jpg`` inside the media
        directory the runner named in its last status reply, and inside nothing else. The index is
        the frame's own number in the recording (``%06d.jpg`` as the media writer wrote it), the
        role is one of the two recorded cameras, the way may not leave that directory, no part of
        it may be a symlink, and the file may not be enormous. A live console serves only the
        private directory it made for the client now running."""
        app = self.server.app
        role, _, name = path.removeprefix("/api/dagger/review/").strip("/").partition("/")
        if role not in self.REVIEW_ROLES or not name.endswith(".jpg"):
            raise ValueError("无效的审查媒体路径")
        digits = name.removesuffix(".jpg")
        if not digits.isdigit() or not 0 <= int(digits) <= 999_999:
            raise ValueError("无效的审查媒体序号")
        root = app.dagger_review_media
        if root is None:
            raise FileNotFoundError("没有待审查的接管录制")
        root, index = Path(root), int(digits)
        if app.mode == "live":
            private = app.dagger_private_dir
            if private is None or not root.resolve().is_relative_to(Path(private).resolve()):
                raise ValueError("审查目录不在本次真机客户端的录制目录内")
        relative = Path(role) / "rgb" / f"{index:06d}.jpg"
        target = root / relative
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError("无效的审查媒体路径")
        inside = root.resolve()
        for part in relative.parts:
            inside = inside / part
            if inside.is_symlink():
                raise ValueError("无效的审查媒体路径")
        if not target.is_file():
            raise FileNotFoundError("该帧不存在")
        if target.stat().st_size > self.REVIEW_FRAME_MAX_BYTES:
            raise ValueError("该帧超出大小限制")
        self._send(target.read_bytes(), "image/jpeg")

    def _frame_headers(self, frame, serial) -> dict:
        """A frame's identity as headers. The first two are the original ones. What a G7 takeover
        records beside them (the camera's own clock in milliseconds and which clock, the role and
        the camera) follows, so that an older client ignores it; a frame without the device time
        is served without it, and then a takeover is refused rather than recorded with a made-up
        time. Preview and the policy's input never needed it."""
        headers = {
            "X-Frame-Timestamp-Ns": frame.host_receive_monotonic_ns,
            "X-Frame-Number": frame.frame_number,
            "X-Frame-Serial": str(serial or ""),
        }
        device = getattr(frame, "device_timestamp_ms", None)
        if device is not None:
            headers["X-Frame-Device-Timestamp-Ms"] = repr(float(device))
            headers["X-Frame-Device-Clock"] = str(getattr(frame, "device_clock", None) or "unknown")
        role = getattr(frame, "role", None)
        if role:
            headers["X-Frame-Role"] = str(role)
        return headers

    def _stream(self, key: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        number = None
        idle_since = time.monotonic()
        while not self.server.app.closing.is_set():
            jpeg = self.server.app.cameras.jpeg(key)
            if jpeg and jpeg[0] != number:
                number, data = jpeg
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n"
                )
                self.wfile.write(data + b"\r\n")
                self.wfile.flush()
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since > 5:
                return
            self.server.app.closing.wait(0.015)

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler callback name.
        app = self.server.app
        origin = self.headers.get("Origin")
        if (
            not self._host_allowed()
            or (origin is not None and origin != f"http://{self.headers.get('Host')}")
            or not secrets.compare_digest(self.headers.get("X-Control-Token", ""), app.token)
        ):
            self.close_connection = True
            self._json({"error": "请求来源或控制令牌无效，请刷新本机页面"}, 403)
            return
        try:
            if self.headers.get_content_type() != "application/json":
                raise ValueError("请求必须是 application/json")
            length = integer(self.headers.get("Content-Length", 0), "请求大小", 0, 65536)
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("请求必须是 JSON 对象")
            self._json(app.mutate(urlsplit(self.path).path, payload), HTTPStatus.ACCEPTED)
        except (ValueError, TypeError, OSError, RuntimeError, ImportError) as exc:
            self._json({"error": str(exc)}, 400)


def main() -> None:
    parser = argparse.ArgumentParser(description="BiyiVLA 本机推理控制台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--checkpoint-root", type=Path, default=REPO_ROOT / "checkpoints")
    parser.add_argument("--policy-python", default=Settings.policy_python)
    parser.add_argument("--robot-python", default=sys.executable)
    parser.add_argument("--avp-root", type=Path, default=Settings.avp_root)
    parser.add_argument("--emergency-snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT_DIR)
    parser.add_argument("--dagger-sim-socket", type=Path, help="仅离线 G7 模拟 IPC，禁止实物执行")
    parser.add_argument(
        "--dagger-live",
        action="store_true",
        help="在真机客户端里启用 G7 手部接管并录制（实物执行；需给出手套串口、闭合量的标定证据，"
        "并由操作者配置接管的起始抓握模式）",
    )
    parser.add_argument("--glove-port", help="--dagger-live 用的 G7 串口")
    parser.add_argument(
        "--glove-sdk-dir", type=Path, help="G7 SDK 目录（默认 $G7_SDK_DIR 或 ~/G7_sdk_1.2.8.7_linux_x86_64）"
    )
    parser.add_argument(
        "--aperture-neutral-mm", type=float, help="张开手的拇指尖–食指尖距离（仅 --closure-source aperture）"
    )
    parser.add_argument(
        "--aperture-active-mm", type=float, help="捏紧时的拇指尖–食指尖距离（仅 --closure-source aperture）"
    )
    parser.add_argument(
        "--closure-source",
        choices=CLOSURE_SOURCES,
        default=None,
        help="手部闭合量的来源（默认 index_flexion，即校准后的 AVP 特征；aperture 指尖距离须显式选择）",
    )
    parser.add_argument(
        "--closure-evidence", type=Path, help="闭合量标定证据记录（make_closure_evidence.py）；没有它接管不会开始"
    )
    parser.add_argument(
        "--dagger-mode",
        choices=DAGGER_MODE_KEYS,
        default=None,
        help="没有可信模式读数时接管起始的抓握模式（AVP 抓握形态 1 自由、2 全握、3 三指、5 捏取、6 双指，"
        "不是 SG100 的 MODE7）：控制台级配置，优先于页面为本次任务选的模式；本身不是可信读数",
    )
    parser.add_argument(
        "--policy-grasp-mode",
        choices=DAGGER_MODE_KEYS,
        default=None,
        help="操作者配置的抓握模式，由推理服务随元数据转给真机客户端；π0.5 只输出 17D 动作、不报告自身抓握模式，"
        "所以它不是可信读数：没有可信读数、也没有 --dagger-mode 时接管以它起始，并如实记为未经可信读数确认",
    )
    parser.add_argument("--dagger-raw-dir", type=Path, default=Settings.dagger_raw_dir, help="接管录制目录")
    parser.add_argument(
        "--dagger-data-dir",
        type=Path,
        default=None,
        help="DAgger 数据保留到的文件夹（默认 /mnt/archive/projects/biyivla_dagger；模拟控制台默认 "
        "<仓库>/data/g7_dagger_sim_data；不带本参数时沿用页面上次应用的目录，记录在 data/ 下，本参数优先）",
    )
    parser.add_argument(
        "--station-lock",
        action="store_true",
        help="真机客户端取工位运动锁（工位负责人的显式选择：此后检查是否有其他发送方、是否重启、手是否已停）",
    )
    parser.add_argument(
        "--no-station-lock",
        action="store_true",
        help="接受并忽略：工位运动锁默认已关闭；保留此参数让旧的启动命令继续可用",
    )
    parser.add_argument("--evaluation-dir", type=Path, default=Settings.evaluation_dir)
    parser.add_argument("--g05-root", type=Path, default=REPO_ROOT.parent / "TestVLA")
    parser.add_argument("--g05-checkpoint-root", type=Path, default=None)
    parser.add_argument("--g05-python", default=os.environ.get("G05_PYTHON"))
    args = parser.parse_args()
    if args.port == args.policy_port:
        parser.error("网页端口与推理端口不能相同")
    if not 1 <= args.port <= 65535 or not 1 <= args.policy_port <= 65535:
        parser.error("端口必须在 1–65535 之间")
    for executable in (args.policy_python, args.robot_python):
        if not Path(executable).is_file():
            parser.error(f"Python 环境不存在：{executable}")
    if args.dagger_live and args.dagger_sim_socket:
        parser.error("--dagger-live 与 --dagger-sim-socket 不能同时使用")
    if args.dagger_live and not args.glove_port:
        parser.error("--dagger-live 需要给出 --glove-port")
    aperture_given = args.aperture_neutral_mm is not None or args.aperture_active_mm is not None
    if args.closure_source == "aperture" and not (
        args.aperture_neutral_mm is not None and args.aperture_active_mm is not None
    ):
        parser.error("--closure-source aperture 需要同时给出 --aperture-neutral-mm 和 --aperture-active-mm")
    if aperture_given and args.closure_source != "aperture":
        # The tip distance is never a fallback: only the explicit aperture source takes it.
        parser.error("指尖距离只在 --closure-source aperture 下使用")
    if aperture_given and not (
        args.aperture_active_mm is not None and 0.0 <= args.aperture_active_mm < args.aperture_neutral_mm
    ):
        parser.error("指尖距离标定需要 0 <= active < neutral，单位毫米")
    if (args.closure_evidence is not None or args.dagger_mode is not None) and not args.dagger_live:
        parser.error("--closure-evidence 和 --dagger-mode 只随 --dagger-live 使用")
    arguments = vars(args)
    arguments.pop("no_station_lock", None)  # accepted and ignored: the interlock is off by default
    app = ControlApp(Settings(**arguments))
    server = ControlServer((args.host, args.port), app)
    # RemoteCamera must use the actual port, including during port=0 tests.
    app.settings.port = server.server_port
    print(f"BiyiVLA 控制台：http://127.0.0.1:{server.server_port}", flush=True)
    print("打开页面后选择 checkpoint、连接相机；硬件不会在网页启动时自动连接。", flush=True)

    def request_shutdown(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, request_shutdown)
    signal.signal(signal.SIGHUP, request_shutdown)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("\n正在按真机 → 相机 → 模型顺序退出…", flush=True)
    finally:
        # Keep HTTP serving while the robot finishes its existing teardown.
        drain = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        drain.start()
        app.close()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
