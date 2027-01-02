"""Core recognizers: rule fast path + LLM main backend (DESIGN-v1 §4).

Optional backends (embedding / decision model / cascade) live in
``intentkit.recognizers.plugins`` and are not exported here.
"""
from .base import (
    DIRECT_HIT,
    GRAY_ZONE,
    LOW_CONFIDENCE,
    AsyncRecognizer,
    Calibrator,
    FastPathRecognizer,
    Recognizer,
    StageResult,
    cancel_requested,
    validate_stage_result,
)
from .llm import AsyncChatFn, CallBudgetExceeded, ChatFn, LLMRecognizer
from .rule import RuleRecognizer

__all__ = [
    "AsyncChatFn",
    "DIRECT_HIT",
    "GRAY_ZONE",
    "LOW_CONFIDENCE",
    "AsyncRecognizer",
    "Calibrator",
    "CallBudgetExceeded",
    "ChatFn",
    "FastPathRecognizer",
    "LLMRecognizer",
    "Recognizer",
    "RuleRecognizer",
    "StageResult",
    "cancel_requested",
    "validate_stage_result",
]
