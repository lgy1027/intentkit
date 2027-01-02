"""Decision-model stage (Jev / Laya style "System One" models).

These models do not generate text. You send a state plus typed questions
(choice / score / noul) and get back probabilities + confidence in one
pass. Intent recognition is exactly a `choice` question, optionally with
extra questions (complexity, urgency, needs-human) answered in parallel
for the policy layer.

Client contract: callable(state, questions) -> answers dict, e.g.
    {"intent": {"choice": "refund",
                "probabilities": {"refund": 0.8, "order_status": 0.2},
                "confidence": 0.75},
     "complexity": {"score": 1.4, "confidence": 0.9}}

`make_http_decision_client` speaks the /v1/systemone shape shared by
TypeSafe's Jev API and Laya's laya-serve, so switching between the hosted
and self-hosted model is a base-URL change.
"""
from __future__ import annotations

import copy
import json
import math
import urllib.request
from typing import Any, Callable, Optional

from ..._http import DECISION_MAX_RESPONSE_BYTES, read_limited
from ...models import Candidate, RecognitionRequest
from ...taxonomy import UNKNOWN, Taxonomy
from ..base import LOW_CONFIDENCE, StageResult
from .common import expand_answers, scoped_specs, three_state

DecisionClient = Callable[[Any, dict], dict]


def make_http_decision_client(
    base_url: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 10.0,
) -> DecisionClient:
    """POST {base_url}/v1/systemone -- Jev (api.typesafe.ai) and
    laya-serve both expose this shape."""
    url = base_url.rstrip("/") + "/v1/systemone"

    def client(state: Any, questions: dict) -> dict:
        payload: dict[str, Any] = {"state": state, "questions": questions}
        if model:
            payload["model"] = model
        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {api_key}"} if api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(read_limited(
                resp, DECISION_MAX_RESPONSE_BYTES).decode("utf-8"))
        return data.get("answers", data)

    return client


class DecisionModelRecognizer:
    name = "decision"

    def __init__(
        self,
        client: DecisionClient,
        extra_questions: Optional[dict] = None,
        include_history: bool = True,
        include_state: bool = False,
        top_k: int = 8,
        direct_threshold: float = 0.85,
        gray_threshold: float = 0.40,
        direct_margin: float = 0.15,
    ):
        self._client = client
        self.extra_questions = extra_questions or {}
        self.include_history = include_history
        # Dialogue state is NOT sent to the (possibly external)
        # decision client by default: it carries slot plaintext
        # and the state signature. Hosts that need state-aware
        # judging opt in explicitly; the signature is stripped
        # even then (see _state_for_client).
        self.include_state = include_state
        self.top_k = max(1, int(top_k))
        self.direct_threshold = direct_threshold
        self.gray_threshold = gray_threshold
        self.direct_margin = direct_margin
        # No last_answers on self (Step B): per-call answers travel
        # in StageResult.answers, so concurrent calls cannot cross.

    def recognize(
        self, request: RecognitionRequest, taxonomy: Taxonomy
    ) -> StageResult:
        # Scope cropped BEFORE the choice question is built: never
        # pay to judge tools the caller already disallowed.
        scoped = scoped_specs(request, taxonomy)
        if not scoped:
            return StageResult(decision=LOW_CONFIDENCE)
        criteria = {
            spec.name: (spec.description or spec.name)
            + (f" 示例:{'/'.join(spec.examples[:2])}" if spec.examples else "")
            for spec in scoped
        }
        criteria[UNKNOWN] = "不属于以上任何意图,或无法判断"
        questions = {
            "intent": {
                "type": "choice",
                "instructions": "用户这句话的意图是什么?",
                "criteria": criteria,
            },
            **self.extra_questions,
        }
        state: Any = request.text
        history = (copy.deepcopy(request.history[-6:])
                   if self.include_history and request.history else None)
        dialogue_state = (_state_for_client(request.state)
                          if self.include_state and request.state else None)
        if history is not None or dialogue_state is not None:
            state = {"user_input": request.text}
            if history is not None:
                state["history"] = history
            if dialogue_state is not None:
                state["dialogue_state"] = dialogue_state

        answers = self._client(state, questions) or {}
        intent_answer = answers.get("intent") or {}
        probabilities = intent_answer.get("probabilities") or {}

        candidates: list[Candidate] = []
        for name, prob in probabilities.items():
            if name != UNKNOWN and not request.allows(name):
                continue
            if name != UNKNOWN and name not in taxonomy:
                continue
            try:
                p = float(prob)
            except (TypeError, ValueError):
                continue
            # Fail-closed: NaN/inf/out-of-range probability is a
            # plugin fault. Clamping NaN with max/min yields 1.0
            # and would launder garbage into a direct hit.
            if not math.isfinite(p) or p < 0.0 or p > 1.0:
                continue
            candidates.append(
                Candidate(name, p, self.name,
                          "decision model probability")
            )
        if not candidates and intent_answer.get("choice"):
            choice = intent_answer["choice"]
            if choice == UNKNOWN or (choice in taxonomy
                                     and request.allows(choice)):
                try:
                    conf = float(intent_answer.get("confidence", 0.5))
                except (TypeError, ValueError):
                    conf = float("nan")
                if math.isfinite(conf) and 0.0 <= conf <= 1.0:
                    candidates.append(
                        Candidate(choice, conf,
                                  self.name, "decision model choice")
                    )
        candidates.sort(key=lambda c: c.confidence, reverse=True)
        ranked = [c for c in candidates if c.intent != UNKNOWN]
        top = ranked[0].confidence if ranked else 0.0
        second = ranked[1].confidence if len(ranked) > 1 else 0.0
        unknown_p = max((c.confidence for c in candidates
                         if c.intent == UNKNOWN), default=0.0)
        decision = three_state(
            top, max(second, unknown_p),
            direct_threshold=self.direct_threshold,
            gray_threshold=self.gray_threshold,
            direct_margin=self.direct_margin)
        return StageResult(
            candidates=candidates[: self.top_k], decision=decision,
            answers={**answers, **expand_answers(
                [(c.intent, c.confidence) for c in ranked],
                self.top_k, self.gray_threshold,
                visible=sum(
                    1 for c in candidates[: self.top_k]
                    if c.intent != UNKNOWN))})


def _state_for_client(state: Any) -> Any:
    """Deep copy of dialogue state with signature material removed.

    Only used on explicit ``include_state=True`` opt-in; keys
    named ``_sig`` (state HMAC) never leave the process."""
    if isinstance(state, dict):
        return {k: _state_for_client(v) for k, v in state.items()
                if k != "_sig"}
    if isinstance(state, list):
        return [_state_for_client(v) for v in state]
    return copy.deepcopy(state)
