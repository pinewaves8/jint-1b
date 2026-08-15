"""质量过滤 —— 长度、评分、语言 ID。

3 个过滤器：
1. length_ok —— 字符数在 [MIN_CHARS, MAX_CHARS]
2. score_ok —— 评分 ≥ 阈值
3. LanguageID —— fasttext 语言 ID（懒加载，可选依赖）

设计原则：
- 纯函数 + 可选依赖（fasttext）
- 单条过滤函数 + 批量过滤函数（pipeline 调用批量版）
- 测试时不依赖 fasttext（mock 即可）
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

# ---------- 默认阈值 ----------


MIN_CHARS = 200        # < 200 chars 几乎都是 noise / boilerplate
MAX_CHARS = 200_000    # > 200K chars 单文档过长，packing 时浪费 > 24 个 8192 上下文窗口
DEFAULT_SCORE_THRESHOLD = 3.0  # FineWeb-Edu 默认阈值


# ---------- 单条过滤函数 ----------


def length_ok(text: str, min_chars: int = MIN_CHARS, max_chars: int = MAX_CHARS) -> bool:
    """文本长度是否在合法区间。

    边界：== min_chars 通过；== max_chars 通过；超界失败。
    """
    n = len(text)
    return min_chars <= n <= max_chars


def score_ok(score: float, threshold: float = DEFAULT_SCORE_THRESHOLD) -> bool:
    """质量评分是否 ≥ 阈值。

    None / 缺失 → 不通过（保守起见丢弃）
    """
    if score is None:
        return False
    return float(score) >= threshold


# ---------- fasttext 语言 ID ----------


@dataclass
class LanguageID:
    """fasttext 语言 ID 包装。

    懒加载模型 —— 第一次调用 detect() 时才下载/读取 model_path。
    缺失模型时所有调用都跳过（返回 None），由调用方决定是否警告。

    使用示例：
        lid = LanguageID(model_path="/content/lid.176.bin")
        lang, conf = lid.detect("Hello world")  # ('en', 0.99)
        lid.is_expected("Hello world", expected="en")  # True
    """

    model_path: Optional[str] = None
    expected_lang: Optional[str] = None   # 期望语言（None 表示不检查）
    min_confidence: float = 0.5            # fasttext 置信度阈值

    _model: object = None                  # fasttext model，私有

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if not self.model_path:
            return  # 未配置路径 → 不工作（返回 None）
        path = Path(self.model_path)
        if not path.exists():
            return  # 模型文件不存在 → 不工作
        try:
            import fasttext  # type: ignore
        except ImportError:
            return  # 未安装 fasttext → 不工作
        self._model = fasttext.load_model(str(path))

    def detect(self, text: str) -> Optional[tuple[str, float]]:
        """返回 (lang_code, confidence)；模型不可用时返回 None。

        fasttext 输出格式：'__label__en' → ('en', conf)
        """
        self._load_model()
        if self._model is None:
            return None
        labels, confidences = self._model.predict(text)
        if not labels:
            return None
        lang = labels[0].replace("__label__", "")
        return lang, float(confidences[0])

    def is_expected(self, text: str) -> bool:
        """返回 True 当：未配置 expected_lang 或检测置信度 ≥ 阈值且语言匹配。"""
        if self.expected_lang is None:
            return True
        result = self.detect(text)
        if result is None:
            return True  # 模型不可用时放过（让其他过滤器兜底）
        lang, conf = result
        return conf >= self.min_confidence and lang == self.expected_lang


# ---------- 批量过滤 ----------


@dataclass
class QualityFilter:
    """组合过滤器（批量）。

    用法：
        qf = QualityFilter(score_threshold=3.0, lid=LanguageID(expected_lang="en"))
        for batch in ds:
            keep_mask = qf.filter_batch(texts, scores)
            texts_kept = [t for t, k in zip(texts, keep_mask) if k]
    """

    score_threshold: float = DEFAULT_SCORE_THRESHOLD
    min_chars: int = MIN_CHARS
    max_chars: int = MAX_CHARS
    lid: Optional[LanguageID] = None

    def keep_one(self, text: str, score: Optional[float] = None) -> bool:
        """单条过滤。"""
        if not length_ok(text, self.min_chars, self.max_chars):
            return False
        if score is not None and not score_ok(score, self.score_threshold):
            return False
        if self.lid is not None and not self.lid.is_expected(text):
            return False
        return True

    def filter_batch(
        self,
        texts: Iterable[str],
        scores: Optional[Iterable[Optional[float]]] = None,
    ) -> list[bool]:
        """批量过滤，返回与 texts 等长的 bool mask。

        Args:
            texts: 文本 iterable
            scores: 评分 iterable，长度应与 texts 一致；None 时所有 score 视为 None
        """
        texts_list = list(texts)
        if scores is None:
            scores_list = [None] * len(texts_list)
        else:
            scores_list = list(scores)
            if len(scores_list) != len(texts_list):
                raise ValueError(
                    f"scores length {len(scores_list)} != texts length {len(texts_list)}"
                )
        return [self.keep_one(t, s) for t, s in zip(texts_list, scores_list)]