"""并行召回，按倒数排名融合候选。"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from typing import Sequence

from ...models import (
    AUTHORITY_NOMINATE_ONLY,
    AUTHORITY_VETO,
    Candidate,
    RecognitionRequest,
    TraceStep,
)
from ...taxonomy import Taxonomy
from ..base import (
    GRAY_ZONE,
    LOW_CONFIDENCE,
    Recognizer,
    StageResult,
    cancel_requested,
    normalize_candidates,
    prepare_plugins,
)


class FusionRecognizer:
    """用于 coarse_retriever。各路等权，融合分数只用于排序。"""

    name = "fusion"

    def __init__(self, recognizers: Sequence[Recognizer], top_k: int = 8):
        """recognizers 为并行召回器，top_k 为最终候选数。"""
        self.recognizers = tuple(recognizers)
        if not self.recognizers:
            raise ValueError("fusion needs at least one recognizer")
        self.top_k = max(1, int(top_k))
        self._pool = ThreadPoolExecutor(max_workers=min(4, len(self.recognizers)))

    @property
    def bounded_top_k(self) -> int:
        return self.top_k

    def prepare(self, taxonomy: Taxonomy) -> None:
        prepare_plugins(taxonomy, self.recognizers)

    @staticmethod
    def _retrieve(plugin, request, taxonomy):
        if cancel_requested():
            return []
        stage = plugin.recognize(copy.deepcopy(request), taxonomy)
        if not isinstance(stage, StageResult):
            raise TypeError("expected StageResult")
        # 旁路诊断候选不参与融合。显式声明有界排名的插件例外。
        if stage.decision == LOW_CONFIDENCE and not getattr(
            plugin, "bounded_top_k", None
        ):
            return []
        return normalize_candidates(stage.candidates)

    def recognize(self, request: RecognitionRequest, taxonomy: Taxonomy) -> StageResult:
        """按白名单过滤、去重并取 Top-K，不传递子插件的参数或直达权限。"""
        allowed = {name for name in taxonomy.names() if request.allows(name)}
        if not allowed or cancel_requested():
            return StageResult(decision=LOW_CONFIDENCE)
        jobs = [
            self._pool.submit(
                copy_context().run, self._retrieve, plugin, request, taxonomy
            )
            for plugin in self.recognizers
        ]
        scores: dict[str, float] = {}
        veto = set()
        trace = []
        # 按配置顺序合并，避免并发完成顺序影响排名。
        for index, job in enumerate(jobs):
            try:
                candidates = job.result()
            except Exception as exc:
                trace.append(
                    TraceStep(self.name, f"source={index} error={type(exc).__name__}")
                )
                continue
            rank = 0
            for candidate in candidates:
                name = candidate.intent
                if name not in allowed:
                    continue
                if candidate.authority == AUTHORITY_VETO:
                    veto.add(name)
                    continue
                rank += 1
                scores[name] = scores.get(name, 0.0) + 1 / (60 + rank)

        names = sorted(scores.keys() - veto, key=lambda n: (-scores[n], n))
        # 用所有召回器都排第一的理论最高分归一化。
        maximum = len(jobs) / 61
        result = [
            Candidate(
                name,
                min(1.0, scores[name] / maximum),
                self.name,
                authority=AUTHORITY_NOMINATE_ONLY,
            )
            for name in names[: self.top_k]
        ]
        return StageResult(
            candidates=result,
            trace=trace,
            decision=GRAY_ZONE if result else LOW_CONFIDENCE,
        )
