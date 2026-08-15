# PLAN.md — 1B 稠密 Transformer 从零搭建 16 天整合版计划

> 当前权威计划（2026-08-13 整合版）。**取代** 早先的 30 天分阶段版本（10M 玩具模型 + 1B 扩参两步走）。直接搭建工业级 1B 稠密架构，跳过小模型过渡。

## 整体总览

1. 合并原 30 天计划里的阶段一（10M 玩具）与阶段二（1B 预训练），**直接搭建 1B 稠密基座**
2. 架构融合 DeepSeek V4、Kimi K3 全部稠密核心创新，叠加自研改良 —— 目标同参数量下更低 PPL、更长上下文、更低显存占用
3. 硬件：Colab T4 16G 训练、Mac mini M4 24G（MLX）推理
4. 调度：双 Claude Code 终端（DeepSeek V4 做训练调度、MiniMax M3 做数据集构建）+ MCP 远程操控 Colab
5. 完整链路：自研 Tokenizer → 1B 超优稠密架构 → 全套显存优化模块 → 数据预处理流水线 → 多阶段预训练循环 → 基座评估权重导出
6. 周期：**16 天**，仅稠密模型，无 MoE / 分布式等冗余干扰

## 前置核心：1B 超优稠密模型架构（融合 DeepSeek V4 + Kimi K3 + 自研改良）

### 基础超参（1B 参数，平衡算力 / 上下文 / 效果）

| 项 | 值 |
|---|---|
| Hidden Size | 2048 |
| Transformer Layers | **26**（比标准 24 层加深，提升拟合能力） |
| GQA | 32 Query Head、8 KV Head |
| FFN | SwiGLU，中间维度 **8704**（加宽，提升长文本语义捕捉） |
| 上下文原生窗口 | **8192** |
| RoPE 长度外推 | 支持到 **32768**（分级缩放） |
| 训练精度 | BF16 |
| 推理精度 | 4 / 8 bit 量化 |

### 核心技术栈（全部手写）

#### 一、DeepSeek V4 核心稠密技术（全部落地 + 自研改良）

1. **MLA 多头隐式注意力（自研改良压缩率）**
   原生 MLA 压缩 KV 向量，叠加**动态压缩倍率**：短文本高压缩、长文本低压缩，比原版 DeepSeek MLA 再省 20% KV 显存
2. 改进型 SwiGLU FFN + 无偏置 RMSNorm
   移除冗余 bias 项，收敛更快、梯度更稳
3. **分级 RoPE 缩放**
   分段式频率缩放，解决超长上下文位置漂移，超越线性缩放
4. **分层预训练损失策略**
   通用文本 loss 权重 + 长文本专项加权 loss

#### 二、Kimi K3 稠密核心优化（全部落地 + 自研升级）

1. **混合滑动窗口注意力 SWA**
   分层设计：底层局部窗口 4096，顶层全局注意力；比 Kimi 原版单层统一窗口兼顾显存与全局依赖
2. **PagedAttention 分页 KV 缓存（自研内存碎片回收）**
   vLLM / Kimi 分页基础上加闲置 KV 张量实时释放，训练峰值显存再降 15%
3. **自适应梯度累积调度器**
   实时监控 GPU 显存，动态调整累积步数，自动规避 OOM
4. **动态激活重计算**
   仅对高显存层开启梯度检查点，低显存层关闭，平衡速度与显存

#### 三、自研额外改良（实现同规模超越）

1. 残差连接预归一化改良：RMSNorm 放在残差外侧，缓解深层模型梯度消失
2. 嵌入层权重衰减解耦：输入 / 输出嵌入单独设优化器权重衰减
3. 自适应 dropout：训练前期高 dropout、后期逐步降低
4. 8 bit Lion 优化器替代 AdamW：同等显存下收敛更快、损失更低

## 16 天分阶段执行流程

### 第一部分：环境、Tokenizer、数据预处理流水线（Day1~4）

**Day1：环境搭建 + Claude MCP 远程 Colab 打通**
- Colab 固定环境模板：torch2.4、accelerate、bitsandbytes、datasets
- 预写显存监控脚本
- Windows PowerShell 双 Claude 终端配置
  - 终端 1：DeepSeek V4 后端，MCP 绑定 Colab，负责架构、训练、显存调优
  - 终端 2：MiniMax M3 后端，负责数据集生成、清洗、过滤
- MCP 服务远程调试：实现一键下发代码、实时拉取 T4 显存 / 训练日志

**Day2：从零手写完整 BPE Tokenizer（SentencePiece byte-level BPE + 6 个特殊 token）**
- 纯原生 Python 实现 BPE 训练、merge 合并、encode / decode（与 Llama 2 / Kimi K2 算法一致）
- 6 个特殊 token（按设计决策 A+B 路线）：
  - `<|endoftext|>` —— 预训练文档边界
  - `<|sql_start|>` / `<|sql_end|>` —— SQL 代码块边界（SFT loss 掩码用）
  - `<|sql_prefix|>` / `<|sql_middle|>` / `<|sql_suffix|>` —— FIM 三件套（SQL 补全训练用）
- 总 vocab = 32,000 (BPE) + 6 (特殊) = 32,006
- 配套工具：FIM 切分（prefix/suffix/middle 三种模式，默认比例 0.5/0.3/0.2）
- 脚本功能：批量语料分词、缓存 token 数据集、动态 padding / truncation 适配 8192 窗口
- 测试：17 个 pytest 用例覆盖训练 / 往返 / 特殊 token / FIM / save-load
- 产出：独立 Tokenizer 工具类，预训练、SFT 通用

**Day3：预训练数据集构建与预处理流水线**
- 数据来源与配额（已决策）：
  - 英文主语料 `HuggingFaceFW/fineweb-edu` sample-100BT 子集，取 ~48B tokens
  - 中文语料 `opencsg/chinese-fineweb-edu` V2，取 ~12B tokens
  - 评测验证集 `Salesforce/wikitext-103-v1` val+test（**不进训练**，仅 Day15 评测）
  - 总训练量 **60B tokens**（80% 英文 + 20% 中文，按 token 数）
- **落盘方案（已决策）**：Google Drive 100GB/200GB（¥8-15/月）—— raw parquet + tokenized bin 全部落 Drive，Colab 临时盘零占用；训练时 `np.load(..., mmap_mode='r')` 零拷贝
- 自研预处理全链路（无第三方封装）：
  - fasttext 语言 ID 二次过滤（中文混合时关键）
  - 长度过滤（200 ~ 200K chars）
  - MinHash LSH 去重（5-gram, 128 perm, 阈值 0.7）—— FineWeb-Edu 自带去重不含模糊去重
  - 质量评分过滤（score ≥ 3）
  - 调用 Day2 BPETokenizer 批量 tokenize
  - 8192-token 序列打包，序列间加 `<|endoftext|>` (id 32000)
  - 输出 uint16 numpy array → `checkpoints/tokenized/english.bin` / `chinese.bin` / `mixed.bin` / `meta.json`
- 调用 MiniMax M3 批量修复残缺文本、扩充长文本样本（terminal B 工作）
- 缓存 token 化数据集，避免重复分词占用 GPU 显存

**Day4：数据加载器、采样器、损失函数手写**
- 动态批次采样器：按文本长度分组，减少 padding 冗余显存
- Next-token 交叉熵损失实现，支持长短文本加权 loss（DeepSeek 分层损失策略）
- 损失可视化脚本，实时输出训练 PPL 困惑度计算逻辑

### 第二部分：从零手写全套 1B 稠密模型架构（Day5~8）

> 全程不调用 `transformers` 现成 Attention / FFN 层，所有模块独立手写 PyTorch 代码，融合全部 DeepSeek + Kimi 先进技术

**Day5：底层基础组件手写**
- 无偏置 RMSNorm、改良 SwiGLU FFN
- 分级改良 RoPE 位置编码（支持 32768 上下文外推）
- GQA 分组查询注意力基础模块

**Day6：核心创新模块 1 —— 改良版 MLA（DeepSeek V4 核心）**
- 实现 KV 隐向量压缩、动态压缩倍率逻辑
- 原生 GQA 与 MLA 代码对照，打印显存占用差值
- 封装完整 MLA 注意力层，支持滑动窗口掩码兼容

**Day7：核心创新模块 2 —— 分层混合滑动窗口 SWA + PagedAttention（Kimi K3 核心）**
- 分层掩码实现：底层局部窗口、顶层全局注意力
- 手写分页 KV 缓存管理、闲置张量自动回收逻辑
- 融合 MLA + SWA 双层优化，构建完整 TransformerBlock

**Day8：完整 1B 模型组装 + 显存优化模块集成**
- 堆叠 26 层 TransformerBlock，组装完整 1B 稠密基座
- 集成全套显存优化工具（全部手写）：
  - 选择性梯度检查点（自适应激活重计算）
  - 8 bit Lion 优化器（替代 AdamW，显存减少 75%）
  - BF16 混合精度训练上下文管理器
  - 自适应梯度累积调度器（实时监控显存自动调 step）
- 完整模型打印参数量、各层显存占用统计脚本

### 第三部分：训练循环、显存调优、Colab 完整 1B 预训练（Day9~14）

**Day9：完整可断点续训训练循环手写**
- 训练流程：前向传播、损失计算、反向传播、梯度裁剪、优化器更新
- 断点保存 / 加载逻辑：模型权重、优化器状态、学习率、训练步数全部缓存
- 余弦退火 warmup 学习率调度器（适配 1B 大模型预训练）
- 训练日志系统：实时记录 loss、PPL、token/s、GPU 显存峰值、梯度范数

**Day10：显存优化对照实验（T4 16G 极限压测）**
- 分组消融实验，验证每项技术显存收益
- 消融顺序：基线（GQA 无优化）→ +MLA → +MLA +SWA → +分页 KV → +梯度检查点 + 8 bit Lion
- **目标**：全套叠加 1B 模型 batch_size=8 训练稳定不溢出

**Day11~12：第一阶段预训练 —— 通用文本拟合**
- 启动 Colab T4 远程训练（MCP 一键下发脚本）
- 训练目标：基础通用文本拟合，warmup 1000 步，基础学习率 2e-4
- 每 0.5 epoch 自动保存 checkpoint，Claude 终端实时回流 loss / 显存日志
- 监控指标：训练 PPL 持续下降，梯度无爆炸 / 消失

**Day13~14：第二阶段长文本专项预训练（DeepSeek 分层预训练策略）**
- 切换长文本数据集，调高长文本 loss 权重，降低学习率至 5e-5
- 完全启用分层 SWA、32k RoPE 外推
- 消融对比：同 1B 参数量，对比原版 DeepSeek 1B、Kimi 稠密 1B 公开 PPL
- 训练完成后导出 FP16 完整基座权重，云端存储，用于后续 SQL SFT 微调

### 第四部分：基座评估、架构技术复盘（Day15~16）

**Day15：自研多维度模型评估脚本**
- 基础指标：验证集 PPL
- 生成能力评估：top-p / top-k 采样、长文本续写流畅度
- 长上下文能力测试：32k 上下文填充文本，测试信息遗忘程度
- 对比同规模 DeepSeek 1B、Kimi 稠密 1B 公开评测数据

**Day16：全套技术复盘与代码标准化封装**
- 整理架构创新清单，区分 DeepSeek 原生技术、Kimi 原生技术、自研改良点
- 记录 T4 训练踩坑大全：OOM 解决方案、loss 震荡、梯度异常、长文本位置漂移
- 分层封装代码仓库：Tokenizer、model_arch、data_process、train_loop、eval
- 输出完整文档：1B 架构参数说明、显存优化原理、Colab 远程 MCP 调度流程

## 架构性能优势（同 1B 规模超越 DeepSeek V4 1B、Kimi K3 稠密 1B）

1. **显存占用更低**
   MLA 动态压缩 + 分层 SWA + 分页 KV 自动回收 —— 训练峰值显存比 DeepSeek 原版 MLA 降 20%，比 Kimi 单层滑动窗口降 15%；T4 16G 可承载更大批次

2. **长上下文能力更强**
   分级 RoPE 外推 + 分层混合注意力 —— 32k 上下文信息留存优于二者单层设计，长文本 PPL 更低

3. **收敛速度更快**
   8 bit Lion 优化器、解耦权重衰减、自适应 dropout —— 同等训练步数下 loss / PPL 全面优于 AdamW 训练的同规模基座

4. **参数利用率更高**
   加宽 SwiGLU FFN、26 层深度残差改良 —— 1B 参数量下语义表征、文本生成质量超过标准 24 层 DeepSeek / Kimi 1B 稠密模型

## 配套衔接（本阶段完成后无缝进入 SQL SFT 微调）

1. 基于导出的 1B 基座，搭建 SQL 对话 SFT 数据集
2. 实现 QLoRA 轻量化微调，对比全参数微调显存差异
3. 微调完成导出 LoRA 权重，合并基座后下发本地 Mac mini 做 MLX 量化推理

---

**版本历史**
- 2026-08-13：整合版（取代 30 天分阶段版本）。本计划是当前权威源，所有代码与决策以此为准
