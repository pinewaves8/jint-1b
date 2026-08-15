"""3 个数据源的元信息声明（HF path、schema、过滤规则）。

用法：
    from src.data.sources import FINEWEB_EDU, CHINESE_FINEWEB_EDU, WIKITEXT_103
    ds = load_dataset(WIKITEXT_103.hf_path, name=WIKITEXT_103.hf_config, split="validation", streaming=True)
    for batch in ds:
        text = batch[WIKITEXT_103.text_column]
        ...

注意：
- WIKITEXT_103.hf_path = "Salesforce/wikitext"（不是 wikitext-103-v1）
- hf_config = "wikitext-103-raw-v1"（raw 版本，不含 <unk>）
- 工具层（tools/download_data.py）已自动设 HF_ENDPOINT 走 hf-mirror.com

设计原则：
- dataclass 不可变配置（避免运行时被误改）
- 每个 source 自带 default 过滤参数（与 quality.py 协同）
- 列名集中声明（避免 magic string 散落各处）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class DataSource:
    """单个数据源的不可变元信息。"""

    # ---------- HF Hub 定位 ----------
    hf_path: str                  # e.g. "HuggingFaceFW/fineweb-edu"
    hf_config: Optional[str]      # e.g. "sample-100BT"；None 表示默认 config
    splits: tuple[str, ...]       # 要使用的 split（train / val / test）

    # ---------- 数据 schema ----------
    text_column: str              # 文本所在列名
    score_column: Optional[str]   # 教育性评分列名；None 表示无评分

    # ---------- 过滤规则 ----------
    expected_lang: str            # 期望语言代码："en" / "zh"
    default_score_threshold: float = 0.0  # 评分阈值；0 表示不过滤

    # ---------- 说明 ----------
    description: str = ""

    # ---------- 配额 ----------
    target_tokens: int = 0        # 该 source 期望产出 token 数（0 = 不限）

    # ---------- 路径（Google Drive 上的相对路径，由 pipeline 拼接） ----------
    drive_subdir: str = ""        # e.g. "raw/fineweb_edu"

    def __post_init__(self) -> None:
        if not self.hf_path:
            raise ValueError("hf_path 不能为空")
        if not self.splits:
            raise ValueError("splits 不能为空")
        if not self.text_column:
            raise ValueError("text_column 不能为空")


# ---------- 3 个数据源的具体配置（已锁定） ----------


FINEWEB_EDU = DataSource(
    hf_path="HuggingFaceFW/fineweb-edu",
    hf_config="sample-100BT",      # ~100B tokens 全量；按需拉
    splits=("train",),
    text_column="text",
    score_column="score",          # Snowflake-Arctic-embed 评分
    expected_lang="en",
    default_score_threshold=3.0,    # FineWeb-Edu 官方推荐阈值
    description="英文主语料，100BT 子集；HuggingFaceFW 维护，教育性过滤",
    target_tokens=48_000_000_000,   # 48B tokens
    drive_subdir="raw/fineweb_edu",
)


CHINESE_FINEWEB_EDU = DataSource(
    hf_path="opencsg/chinese-fineweb-edu",
    hf_config=None,                  # card 没列 configs，probe 确认用 default（v2）
    splits=("train",),
    text_column="text",
    score_column="score",            # V2 自带教育性评分
    expected_lang="zh",
    default_score_threshold=3.0,     # 与英文对齐
    description="中文教育语料 V2，420B tokens；OpenCSG 维护，ODC-BY 许可",
    target_tokens=12_000_000_000,    # 12B tokens（占总训练 20%）
    drive_subdir="raw/chinese_fineweb_edu",
)


WIKITEXT_103 = DataSource(
    hf_path="Salesforce/wikitext",
    hf_config="wikitext-103-raw-v1",   # 原始文本版（无 <unk>，更贴近真实评测）
    splits=("validation", "test"),     # 仅 eval，不进训练
    text_column="text",
    score_column=None,                 # 无评分列
    expected_lang="en",
    default_score_threshold=0.0,       # 不过滤
    description="WikiText-103 raw-v1 val+test，~5M tokens；Day15 perplexity 评测",
    target_tokens=0,                   # 不限量（全量保留）
    drive_subdir="raw/wikitext_103",
)


# ---------- 路径工具 ----------


def drive_raw_path(source: DataSource, drive_root: str = "/content/drive/MyDrive/jint") -> str:
    """返回 source 的 raw parquet 在 Google Drive 上的目标路径。"""
    return f"{drive_root}/{source.drive_subdir}"


def drive_tokenized_path(
    source: DataSource,
    filename: str = "tokens.bin",
    drive_root: str = "/content/drive/MyDrive/jint",
) -> str:
    """返回 source 的 tokenized bin 在 Google Drive 上的目标路径。"""
    return f"{drive_root}/tokenized/{source.drive_subdir.replace('raw/', '')}/{filename}"