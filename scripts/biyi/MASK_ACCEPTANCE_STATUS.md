# 掩码训练路径准备状态

隔离树 pi05-mask-acceptance，分支 local/hand-mask-acceptance，基于 92ca5cd。未修改现用 checkout 和其他隔离工作树。无新提交、推送或部署。

Harry 最新指示要求等真实 G7 DAgger 数据完成质检和导出后，再另行指示完整训练入口验收。当前不执行 CPU 完整入口，不连接 GPU 容器，不加载真实 π0.5 权重，只保留代码准备和小型单元。

在该指示到达前已启动过一次显式 CPU 合成入口。它创建了 /tmp/pi05-mask-acceptance-first/clean 与 stats，随后在 TorchDataLoader 合批时因 numpy.str_ 字符串无法转 tensor 而失败，尚未进入模型前向或反传。进程已确认退出，未重跑入口。没有创建优化器，没有 optimizer.step，没有更新或写出权重。保留该已知字符串/tokenizer 问题，不宣称实际 loader 或 Stage 1 完整链路通过。

代码准备包含 loader 的显式离线注入点、sidecar/来源验证、固定 quantile/BiyiVLA/pad 装配和共享 Stage 1 loss 归约函数。普通训练分支继续采用原模型调用和 mean reduction。掩码目标只允许显式 CPU 验收，掩码外记录以固定噪声输入模型，按有效元素归约，禁止监督 padding 与零有效元素。未开启混训或 production mask。

mask_acceptance_test.py 只使用小型确定性 CPU 测试函数，不加载 LeRobot、PI0 模型或 checkpoint，不运行训练入口。15项单元覆盖掩码外臂记录及 padding 的输入/loss/梯度隔离、有效手动作变化、clean 臂监督、默认均值归约、跨模式/来源和零标签拒绝。实际单元形状包括 (2,3,32) loss 掩码与 (3,17) Mode 5 窗口掩码。

完整 loader 的两个来源 batch 形状、实际 PI0Pytorch.forward、预训练模型及固定统计来源的端到端 A/B 尚未验收。计划 batch 为 B×H×32，不能把计划形状当作已测结果。真实数据验证、训练开启与发布需等待 Harry 后续指示。
