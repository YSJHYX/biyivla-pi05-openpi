"""Read-only model catalog; checkpoint formats are never inferred from UI paths."""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
from pathlib import Path
from typing import Any

MODEL_FAMILIES = ("pi05", "g05")
G05_PARTS = (("arm", 0, 6), ("hand_thumb_index", 6, 12), ("hand_middle_ring", 12, 17))


def model_family(value: Any = "pi05") -> str:
    if value not in MODEL_FAMILIES:
        raise ValueError("模型必须选择 pi05 或 g05")
    return value


def g05_root(settings) -> Path:
    if settings.g05_checkpoint_root is not None:
        return settings.g05_checkpoint_root.expanduser().resolve()
    root = settings.g05_root.expanduser().resolve()
    requested = root / "checkpoint"
    return requested if requested.is_dir() or not (root / "checkpoints").is_dir() else root / "checkpoints"


def checkpoint_root(settings, family: str) -> Path:
    return settings.checkpoint_root.resolve() if model_family(family) == "pi05" else g05_root(settings)


def policy_python(settings, family: str) -> str:
    if model_family(family) == "pi05":
        return settings.policy_python
    executable = settings.g05_python or str(settings.g05_root / ".venv" / "bin" / "python")
    # Keep the venv launcher symlink: resolving it can escape the environment
    # and run the base interpreter without the installed g05 dependencies.
    return str(Path(executable).expanduser().absolute())


def model_descriptions(settings) -> list[dict]:
    return [
        {
            "id": family,
            "label": "π0.5 · pi05" if family == "pi05" else "G0.5 · g05",
            "checkpoint_root": str(checkpoint_root(settings, family)),
            "policy_python": policy_python(settings, family),
            "environment_ready": Path(policy_python(settings, family)).is_file(),
            "default_action_horizon": 50 if family == "pi05" else 32,
            "model_action_dim": 32 if family == "pi05" else 27,
            "rtc_strategy": "prefix_guidance" if family == "pi05" else "recompute",
            "resize_images": family == "pi05",
        }
        for family in MODEL_FAMILIES
    ]


def _inside_file(path: Path, root: Path) -> bool:
    return path.is_file() and path.resolve().is_relative_to(root) and path.stat().st_size > 0


def _g05_run_dir(path: Path, root: Path) -> Path | None:
    for candidate in (path.parent, *path.parent.parents):
        if not candidate.is_relative_to(root):
            break
        if _inside_file(candidate / ".hydra" / "config.yaml", root):
            return candidate
    return None


def inspect_g05_checkpoint(path: Path, root: Path) -> dict:
    """Inspect sidecars only. Never unpickle multi-GB weights during discovery."""
    import yaml

    root = root.resolve()
    path = path.resolve()
    details = {"action_horizon": 32, "model_action_dim": 27, "compatible": False, "ready": False}
    if not path.is_relative_to(root) or not _inside_file(path, root):
        return {**details, "reason": "g05 checkpoint 不存在或超出配置目录"}
    run = _g05_run_dir(path, root)
    if run is None or not _inside_file(run / "dataset_stats.json", root):
        return {**details, "reason": "g05 需要同一 run 下的 .hydra/config.yaml 和 dataset_stats.json"}
    try:
        config_path = run / ".hydra" / "config.yaml"
        if config_path.stat().st_size > 2_000_000 or (run / "dataset_stats.json").stat().st_size > 50_000_000:
            raise ValueError("配置或统计文件过大")
        cfg = yaml.safe_load(config_path.read_text())
        horizon = cfg.get("data", {}).get("action_size", 32)
        if isinstance(horizon, bool) or not isinstance(horizon, int) or not 2 <= horizon <= 512:
            raise ValueError("g05 action_size 必须是 2–512 的整数")
        details["action_horizon"] = horizon
        processor = cfg.get("model", {}).get("processor", {})
        override = cfg.get("data", {}).get("processors", {}).get("rm65_sg100", {})
        processor = {**processor, **override}
        compatible_processor = str(processor.get("_target_", "")).endswith(".RM65SG100Processor")
        with (run / "dataset_stats.json").open() as source:
            stats = json.load(source)
        stats = stats.get("rm65_sg100", stats)
        compatible_stats = all(
            all(key in stats.get(domain, {}) for key, _, _ in G05_PARTS) for domain in ("action", "state")
        )
        compatible = compatible_processor and compatible_stats
        return {
            **details,
            "ready": True,
            "run_dir": str(run),
            "compatible": compatible,
            "reason": None
            if compatible
            else "这是基座或其他机器人的权重；需要 RM65SG100Processor 与本任务的 17 维统计量",
        }
    except (ValueError, TypeError, AttributeError, KeyError, OSError, yaml.YAMLError) as exc:
        return {**details, "reason": f"g05 配置/统计量无法读取：{exc}"}


def discover_g05_checkpoints(root: Path) -> list[dict]:
    root = root.resolve()
    result = []
    if not root.is_dir():
        return result
    for path in sorted({*root.rglob("*.pt"), *root.rglob("*.pth")}):
        if path.name.startswith(("action_tokenizer", "optimizer", "scheduler")):
            continue
        if not path.resolve().is_relative_to(root) or not _inside_file(path, root):
            continue
        stat = path.stat()
        details = inspect_g05_checkpoint(path, root)
        result.append(
            {
                "id": str(path.relative_to(root)),
                "name": path.parent.parent.name + "/" + path.name,
                "group": str(path.parent.relative_to(root)),
                "path": str(path.resolve()),
                "size_gb": round(stat.st_size / 1024**3, 2),
                "modified": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "model_family": "g05",
                **details,
            }
        )
    return sorted(result, key=lambda entry: entry["modified"], reverse=True)


def resolve_g05_checkpoint(root: Path, value: str) -> tuple[Path, dict]:
    if not isinstance(value, str) or not value:
        raise ValueError("请选择 g05 checkpoint")
    root = root.resolve()
    path = (root / value).resolve()
    if not path.is_relative_to(root) or path.suffix not in (".pt", ".pth"):
        raise ValueError("g05 checkpoint 必须是配置目录内的 .pt/.pth 文件")
    details = inspect_g05_checkpoint(path, root)
    if not details["ready"] or not details["compatible"]:
        raise ValueError(details["reason"])
    return path, details
