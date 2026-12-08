"""Adapt TestVLA's RM65/SG100 inference pipeline to the local 17D contract.

The model, processor, history construction and postprocessing are owned by
TestVLA. This module only translates the two cameras/state and physical parts.
No pi05 weights, normalization or RTC guidance are applied to g05.
"""

from __future__ import annotations

import argparse
import importlib.util
import logging
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

from scripts.biyi_web.model_catalog import G05_PARTS


def g05_observation(observation: dict, shape_meta: dict) -> dict:
    state = np.asarray(observation["state"], dtype=np.float32)
    if state.shape != (17,) or not np.all(np.isfinite(state)):
        raise ValueError("g05 需要有限的 state[17]（绝对弧度）")
    prompt = observation.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("g05 需要非空任务指令")
    images = {}
    for item in shape_meta["images"]:
        key = item["key"]
        if item.get("dummy"):
            shape = item.get("raw_shape") or item.get("shape")
            if not shape or len(shape) != 3:
                shape = (3, 256, 256)
            images[key] = np.zeros(tuple(shape), dtype=np.uint8)
            continue
        if key not in ("head", "wrist"):
            raise ValueError(f"RM65 g05 checkpoint 包含未知相机：{key}")
        image = np.asarray(observation["images"][key])
        if image.ndim != 3 or image.dtype != np.uint8:
            raise ValueError(f"{key} 必须是 uint8 RGB 图像")
        if image.shape[-1] == 3:
            image = np.moveaxis(image, -1, 0)
        if image.shape[0] != 3:
            raise ValueError(f"{key} 必须包含 3 个 RGB 通道")
        images[key] = np.ascontiguousarray(image)
    return {
        "images": images,
        "state": {key: state[start:end].copy() for key, start, end in G05_PARTS},
        "task": prompt,
        "embodiment_type": "rm65_sg100",
        "frequency": 30,
    }


def physical_actions(parts: dict, horizon: int) -> np.ndarray:
    arrays = []
    for key, start, end in G05_PARTS:
        if key not in parts:
            raise ValueError(f"g05 输出缺少物理部件 {key}，不能执行真机")
        value = parts[key]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value, dtype=np.float32)
        if value.shape == (1, horizon, end - start):
            value = value[0]
        if value.shape != (horizon, end - start) or not np.all(np.isfinite(value)):
            raise ValueError(f"g05 {key} 输出必须是有限的 [{horizon},{end - start}] 绝对弧度")
        arrays.append(value)
    return np.concatenate(arrays, axis=-1)


class G05Policy:
    def __init__(self, native: Any, processor: Any, inferencer: Any, horizon: int, mode: str):
        self.native = native
        self.processor = processor
        self.inferencer = inferencer
        self.horizon = horizon
        self.mode = mode
        self.sub_processor = native.resolve_processor(processor, {"embodiment_type": "rm65_sg100"})
        self.history = native.ChunkedPolicyWrapper(inferencer, processor, action_steps=1)
        self.metadata = {
            "model_family": "g05",
            "model_action_dim": 27,
            "physical_action_dim": 17,
            "action_horizon": horizon,
            "observation_contract": "BIYIVLA-PI05-OPENPI",
            "resize_images": False,
            "hand_state_source": "sdk_mode7_feedback",
            # g05's deployment "RTC" is recomputing each call, not pi05's
            # previous-tail guidance. Never advertise guidance support.
            "rtc": False,
            "rtc_strategy": "recompute",
            "inference_mode": mode,
            "execution_horizon": 1 if mode == "rtc" else None,
        }

    def new_session(self):
        return G05Policy(self.native, self.processor, self.inferencer, self.horizon, self.mode)

    def infer(self, observation: dict) -> dict:
        if "rtc" in observation:
            raise ValueError("g05 不接受 pi05 的 action_prefix 引导；g05 RTC 使用逐次重算")
        raw = g05_observation(observation, self.sub_processor.shape_meta)
        # TestVLA exposes its task/history adapter through these private APIs.
        self.native._parse_task_and_plan(raw)  # noqa: SLF001
        self.history._update_buffers(raw)  # noqa: SLF001
        inputs = self.native.build_obs_dict(
            raw,
            self.processor,
            frame_buffers=self.history._frame_buffers,  # noqa: SLF001
            state_buffers=self.history._state_buffers,  # noqa: SLF001
        )
        predictions, timing = self.inferencer.infer_with_timing([inputs])
        output = {
            "actions": physical_actions(predictions[0], self.horizon),
            "policy_timing": timing,
            "model_family": "g05",
            "inference_mode": self.mode,
        }
        if isinstance(predictions[0].get("_cot_text"), str):
            output["cot_text"] = predictions[0]["_cot_text"]
        return output


def load_policy(args) -> G05Policy:
    root = args.g05_root.resolve()
    sys.path.insert(0, str(root / "src"))
    os.chdir(root)  # TestVLA config resolvers and tokenizer paths are relative to its root.
    entrypoint = root / "scripts" / "serve_policy_mem.py"
    spec = importlib.util.spec_from_file_location("_biyivla_g05_native_serve", entrypoint)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 g05 推理入口：{entrypoint}")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    run = native.find_run_dir(str(args.checkpoint))
    cfg = native.load_config_from_run_dir(
        run,
        str(args.checkpoint),
        [
            f"model.model_arch.fm.num_flow_samples={args.num_steps}",
        ],
    )
    override = cfg.data.get("processors", {}).get("rm65_sg100", {})
    target = str(override.get("_target_", cfg.model.processor.get("_target_", "")))
    if not target.endswith(".RM65SG100Processor"):
        raise ValueError("请选择使用 RM65SG100Processor 训练的 g05 checkpoint")
    if "embodiment_datasets" in cfg.data:
        native.filter_embodiment(cfg, "rm65_sg100")
    import torch

    torch.manual_seed(args.seed)
    policy, processor = native.setup(cfg, device=args.device)
    inferencer = native.PolicyInferencer(policy, processor, device=args.device)
    return G05Policy(native, processor, inferencer, int(cfg.data.action_size), args.mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="TestVLA g05 → BiyiVLA 17D WebSocket adapter")
    parser.add_argument("--g05-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--mode", choices=("standard", "rtc"), default="standard")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    policy = load_policy(args)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    class SessionServer(WebsocketPolicyServer):
        def _new_session_policy(self):
            # The GPU model is shared; observation history is isolated per
            # connection. All sessions use the server's single model worker.
            return policy.new_session()

    logging.info("g05 就绪：%s，actions[%d,17]，模式=%s", args.checkpoint, policy.horizon, args.mode)
    SessionServer(policy=policy, host=args.host, port=args.port, metadata=policy.metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
