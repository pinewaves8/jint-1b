# CLAUDE.md

本文件为 Claude Code (claude.ai/code) 在此仓库工作时提供指引。

## 项目：1B 稠密 Transformer，从零手写实现

16天构建一个 1B 参数稠密 Transformer 基座，直接搭建工业级 1B 稠密架构（**跳过小模型过渡**），融合 DeepSeek V4、Kimi K3 全部稠密核心创新并叠加自研改良，目标同参数量下更低 PPL、更长上下文、更低显存占用。每个架构模块都用原生 PyTorch 实现 —— 模型本体不使用 `transformers.Llama*` 这种高层封装。

**本阶段（Day1~16）只覆盖基座构建**（Tokenizer → 架构 → 显存优化 → 数据 → 训练 → 评估）。SQL SFT 微调与本地 Mac 推理是后续衔接任务，不在本文件范围内。

**当前状态**：仓库处于脚手架阶段 —— `src/` 还不存在。`readme.txt` 是 Claude CLI 的 settings 桩。

## 明确不在范围内

执行任何任务前先确认 —— 这是本项目区别于"直接训个 Llama"的关键护栏：

- **MoE / 稀疏模型** —— 仅稠密
- **多节点分布式训练** —— 仅单卡
- **强化学习 / RLHF / DPO** —— 仅预训练 +（后续衔接的）SFT
- **针对 Transformer 本体的高层 `transformers` 模型包装** —— `Trainer`、`AutoTokenizer` 可用，`LlamaForCausalLM` 不可用
- **小模型过渡** —— 直接 1B，不做 10M 玩具

## 架构（1B 稠密配置，已定）

未经用户明确要求不得修改：

- **隐藏维度**：2048
- **层数**：26
- **注意力**：GQA —— 32 个 Query 头、8 个 KV 头；叠 **MLA 动态压缩** + **分层混合 SWA** + **PagedAttention（带闲置 KV 回收）**
- **FFN 维度**：8704（SwiGLU，无 bias）
- **上下文**：原生 8192；**分级 RoPE 外推**支持 32768
- **归一化**：无偏置 RMSNorm，**残差外侧预归一化**（缓解深层梯度消失）
- **优化器**：**8 位 Lion**（替代 AdamW）
- **训练精度**：BF16；**推理精度**：4/8 位量化

## 模块清单（按归属分类）

### DeepSeek V4 稠密核心（落地 + 自研改良）
- **MLA 多头隐式注意力**：加**动态压缩倍率**（短文本高压缩、长文本低压缩），比原版再省 20% KV 显存
- 改良 SwiGLU FFN（移除 bias）+ 无偏置 RMSNorm
- **分级 RoPE 缩放**（分段式，超越线性缩放）
- 分层预训练损失策略（通用 + 长文本加权）

### Kimi K3 稠密核心（落地 + 自研升级）
- **分层混合滑动窗口 SWA**：底层局部窗口 4096，顶层全局注意力
- **PagedAttention + 闲置 KV 实时回收**：训练峰值显存再降 15%
- 自适应梯度累积调度器（实时监控显存调 step）
- 动态激活重计算（选择性梯度检查点）

### 自研额外改良
- 残差连接预归一化改良（RMSNorm 残差外侧）
- 嵌入层权重衰减解耦
- 自适应 dropout（前期高、后期低）
- 8 位 Lion 优化器

## 计划目录结构

```
src/
  tokenizer/
    bpe.py                  # 自研 BPE（Llama 风格）
    special_tokens.py       # <|endoftext|>、<|sql_start|>、<|sql_end|>、填充/截断
  model/
    rmsnorm.py              # 无偏置 + 残差外侧预归一化
    rope.py                 # 分级 RoPE（支持 32k 外推）
    swiglu.py               # 移除 bias 的 SwiGLU FFN
    attention.py            # GQA + MLA 动态压缩 + 分层 SWA + PagedAttention（带闲置回收）
    block.py                # 单个 TransformerBlock
    transformer.py          # 完整 1B 模型（26 层装配）
  optim/
    lion_8bit.py            # 8 位 Lion 优化器
    schedule.py             # 余弦退火 + warmup
    grad_accum_scheduler.py # 自适应梯度累积（按显存动态调 step）
    selective_checkpoint.py # 选择性梯度检查点
    weight_decay.py         # 嵌入层权重衰减解耦
    dropout.py              # 自适应 dropout
  data/
    pretrain.py             # FineWeb-Edu + 长文本，去重/过滤/分块
    sampler.py              # 按长度分组动态批次采样
    loss.py                 # Next-token 交叉熵 + 长短文本加权
  train/
    pretrain_loop.py        # 多阶段、可断点续训、BF16、每 0.5 epoch 保存
  eval/
    perplexity.py
    textgen.py              # top-k/top-p 采样
    long_context.py         # 32k 上下文信息留存测试
  mcp/
    colab_server.py         # 远程下发训练 + 实时拉取 T4 显存/日志
notebooks/
  colab_pretrain_stage1.ipynb
  colab_pretrain_stage2.ipynb
configs/
  base_1b.json              # 锁定的架构配置
  pretrain_stage1.json
  pretrain_stage2.json
```

## 16天执行流程

### 第一部分：环境 + Tokenizer + 数据（Day1~4）
- Day1：Colab T4 环境模板 + Windows PowerShell 双 Claude 终端 + MCP 远程打通
- Day2：从零手写 BPE（含 `<|sql_start|>`、`<|sql_end|>` 特殊 token）
- Day3：FineWeb-Edu + 长文本语料，自研预处理流水线
- Day4：动态批次采样器 + Next-token 损失 + 长短文本加权 loss

### 第二部分：1B 模型架构（Day5~8）
- Day5：无偏置 RMSNorm + 改良 SwiGLU + 分级 RoPE + 基础 GQA
- Day6：改良 MLA（动态压缩），与 GQA 显存对照
- Day7：分层 SWA + PagedAttention（带闲置回收）+ 完整 TransformerBlock
- Day8：26 层完整装配 + 全套显存优化集成

### 第三部分：训练 + Colab 1B 预训练（Day9~14）
- Day9：可断点续训训练循环（余弦退火 + warmup + 全状态 checkpoint）
- Day10：显存优化消融对照（基线 → MLA → +SWA → +分页KV → +检查点+8位Lion），**目标 batch_size=8 稳定不溢出**
- Day11~12：阶段一 —— 通用文本拟合（warmup 1000 步、基础 LR 2e-4）
- Day13~14：阶段二 —— 长文本专项（LR 降至 5e-5、长文本加权 loss、32k RoPE 外推）

### 第四部分：评估 + 复盘（Day15~16）
- Day15：多维评估（验证 PPL、生成质量、32k 上下文测试、对照 DeepSeek/Kimi 1B 公开指标）
- Day16：技术复盘（区分原生/自研改良点）、踩坑清单、代码分层封装、文档

## 常用命令

当前 shell 模板（`readme.txt`）：

```bash
claude --settings "$env:USERPROFILE\.claude\settings.minimax.json" code
```

模块就绪后预计命令（脚手架落地时校正）：

```bash
# 训练
python -m src.train.pretrain_loop --config configs/pretrain_stage1.json --resume latest
python -m src.train.pretrain_loop --config configs/pretrain_stage2.json --resume latest

# 评估
python -m src.eval.perplexity    --ckpt checkpoints/base_1b/
python -m src.eval.long_context  --ckpt checkpoints/base_1b/ --ctx 32768

# MCP 远程下发
python -m src.mcp.colab_server --host 0.0.0.0 --port 8765
```

## 硬件约束（决定实现取舍）

- **训练 GPU**：Colab T4 16G 是硬性目标 —— 全套优化叠加后 batch_size=8 稳定不溢出。
- 优化组合是必需而非可选：MLA 动态压缩 + 分层 SWA + 分页 KV 自动回收 + 选择性检查点 + 8 位 Lion + 自适应梯度累积。
- 任何在 T4 16G 上跑不动的新模块，先用 `grad_accum_scheduler` 压一遍 batch_size，再决定是否要重写。
- **推理**（衔接阶段）：Mac mini M4 24G，通过 mlx-lm。

## 多终端调度（MCP）

两个 Claude Code 终端并行，通过 MCP 与 Colab 协调：

- **终端 A（DeepSeek V4 后端）**：`src/model/`、`src/optim/`、`src/train/`、`src/mcp/` —— 架构、训练、显存调优
- **终端 B（MiniMax M3 后端）**：`src/data/`、`src/tokenizer/special_tokens.py`（token 集需双方确认）、`src/eval/` —— 数据生成、清洗、过滤、评估

Day3 数据预处理会调用 MiniMax M3 批量修复残缺文本、扩充长文本样本 —— 终端 B 的工作。跨域修改需用户明确授权。

## 衔接（本阶段完成后）

Day16 后将进入：
1. SQL 对话 SFT（QLoRA + 全参数对照）
2. LoRA 权重合并 + MLX 量化导出
3. Mac mini M4 24G 本地推理

这部分内容在 Day16 收尾后再写入本文件。

## 参考资料

阶段划分、每日里程碑、技术归属的权威来源是 [`PLAN.md`](./PLAN.md)（2026-08-13 整合版）。当仓库与计划出现偏差时，先向用户确认再协调。`CLAUDE.md` 与 `PLAN.md` 不重复 —— `CLAUDE.md` 是给 Claude Code 实例看的约束与上下文，`PLAN.md` 是人看的计划。
