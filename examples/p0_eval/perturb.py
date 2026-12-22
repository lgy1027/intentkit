"""Deterministic ASR-style perturbations for eval utterances (~50 lines).

Applied at dataset-build time to a marked subset; expected labels are
unchanged. Three noise families: punctuation drop, homophone swap,
filler/truncation. No randomness: same input -> same output, so the
frozen eval set is reproducible.
"""
from __future__ import annotations

import re

_HOMOPHONES = {
    "天气": "天汽", "机票": "机漂", "订单": "定单", "退款": "退宽",
    "闹钟": "闹中", "音乐": "音悦", "新闻": "新文", "转账": "转帐",
    "发票": "发漂", "余额": "余鹅", "空调": "空条", "提醒": "提醒",
}
_FILLERS = ("嗯", "那个", "就是说", "呃")


def drop_punctuation(text: str) -> str:
    return re.sub(r"[，。！？、；：,.!?;:]", "", text)


def homophone_swap(text: str) -> str:
    for src, dst in _HOMOPHONES.items():
        if src in text:
            return text.replace(src, dst, 1)
    return text


def add_filler(text: str, seed: int = 0) -> str:
    return _FILLERS[seed % len(_FILLERS)] + text


def truncate_tail(text: str) -> str:
    """Drop a trailing politeness/particle tail, ASR half-sentence style."""
    return re.sub(r"(吧|啊|呀|呢|哦|谢谢|麻烦了)$", "", text.rstrip("。！？"))


_KINDS = (drop_punctuation, homophone_swap, add_filler, truncate_tail)


def perturb(text: str, seed: int) -> str:
    """Apply one noise family chosen by seed; identity if it cannot fire."""
    fn = _KINDS[seed % len(_KINDS)]
    out = fn(text, seed) if fn is add_filler else fn(text)  # type: ignore[operator]
    if out == text:  # fall back to punctuation drop so marking is visible
        out = drop_punctuation(text)
    return out
