"""Core recognizers: rule fast path + LLM main backend (DESIGN-v1 §4).

Optional backends (embedding / decision model / cascade) live in
``intentkit.recognizers.plugins`` and are not exported here.
"""
from .base import (
    AsyncRecognizer,
    Calibrator,
    FastPathRecognizer,
    Recognizer,
    StageResult,
)
from .llm import AsyncChatFn, ChatFn, LLMRecognizer
from .rule import RuleRecognizer

__all__ = [
    "AsyncChatFn",
    "AsyncRecognizer",
    "Calibrator",
    "ChatFn",
    "FastPathRecognizer",
    "LLMRecognizer",
    "Recognizer",
    "RuleRecognizer",
    "StageResult",
]
