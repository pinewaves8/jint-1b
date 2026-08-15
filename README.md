# jint — 1B 稠密 Transformer 从零搭建

> 工业级 1B 稠密 Transformer 基座，原生 PyTorch 手写。融合 DeepSeek V4 + Kimi K3 稠密核心创新（MLA 动态压缩、分层混合 SWA、PagedAttention 带闲置回收、8 bit Lion 等），叠加自研改良。目标：同参数量下更低 PPL、更长上下文、更低显存占用。

## 项目文档

- [`CLAUDE.md`](./CLAUDE.md) — 给 Claude Code 实例看的约束 / 工作流 / 护栏
- [`PLAN.md`](./PLAN.md) — 16 天整合版计划（阶段划分 + 每日里程碑 + 全部模块清单）

## 当前状态

**脚手架阶段（Day1 / 16）** —— `src/` 已建空包，`configs/base_1b.json` 已锁架构数字，显存监控 + MCP 服务骨架已就位。详见 TaskList。

下一阶段：Day2 BPE Tokenizer 从零手写。

## 硬件

- 训练：Colab T4 16G（主） / A100 40G（OOM 兜底）
- 推理：Mac mini M4 24G（衔接阶段，mlx-lm）

## 硬件约束一句话

> T4 16G 是硬性目标 —— MLA 动态压缩 + 分层 SWA + 分页 KV 自动回收 + 选择性梯度检查点 + 8 bit Lion + 自适应梯度累积 是**必需而非可选**。
