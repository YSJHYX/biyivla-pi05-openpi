"""Manual inference evaluation records, independent of robot control."""

from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import re
import secrets

STEPS = (
    ("grasp_pose", "机械手是否切换为抓取形态"),
    ("above_motor", "机械手是否到达电机正上方"),
    ("grasp_motor", "机械手是否成功抓取电机"),
    ("above_fixture", "机械手是否把电机抓到治具上方"),
    ("place_motor", "机械手是否成功把电机放入治具"),
    ("return_home", "机械臂和机械手是否归位并恢复为初始姿态"),
)


def text_field(payload: dict, key: str, limit: int) -> str:
    value = payload.get(key, "")
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"{key} 必须是不超过 {limit} 字符的文本")
    return value.strip()


def save_evaluation(root: Path, payload: dict) -> dict:
    results = payload.get("results")
    if (
        not isinstance(results, dict)
        or set(results) != {key for key, _ in STEPS}
        or any(type(value) is not bool for value in results.values())
    ):
        raise ValueError("请为全部六项评估明确选择是或否")
    family = text_field(payload, "model_family", 20)
    mode = text_field(payload, "mode", 20)
    if family not in ("", "pi05", "g05") or mode not in ("", "standard", "rtc"):
        raise ValueError("无效的模型或推理模式")
    now = datetime.now(timezone.utc)  # noqa: UP017 - Also used in the Python 3.10 robot environment.
    filename = f"evaluation_{now.strftime('%Y%m%dT%H%M%S%fZ')}_{secrets.token_hex(8)}.json"
    success_count = sum(results.values())
    record = {
        "schema_version": 1,
        "id": filename.removesuffix(".json"),
        "evaluated_at": now.isoformat(),
        "evaluation_type": "manual",
        "model_family": family or None,
        "checkpoint": text_field(payload, "checkpoint", 2000) or None,
        "mode": mode or None,
        "notes": text_field(payload, "notes", 4000),
        "steps": [{"id": key, "label": label, "success": results[key]} for key, label in STEPS],
        "success_count": success_count,
        "total_steps": len(STEPS),
        "success_rate": success_count / len(STEPS),
        "success_rate_percent": round(success_count / len(STEPS) * 100, 2),
        "success_rate_definition": "成功步骤数 / 全部六个步骤数",
        "task_success": success_count == len(STEPS),
    }
    content = json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    destination = root / filename
    output = destination.open("x", encoding="utf-8")
    try:
        with output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
    except OSError:
        destination.unlink(missing_ok=True)
        raise
    return {
        "ok": True,
        "path": str(destination),
        "download_url": f"/api/evaluations/{filename}",
        "record": record,
    }


def evaluation_file(root: Path, filename: str) -> Path:
    if not re.fullmatch(r"evaluation_\d{8}T\d{12}Z_[0-9a-f]{16}\.json", filename):
        raise ValueError("评估文件名无效")
    root = root.resolve()
    path = (root / filename).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("评估文件不存在或路径无效")
    if path.stat().st_size > 100_000:
        raise ValueError("评估文件超出大小限制")
    return path
