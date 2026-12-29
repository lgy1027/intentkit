"""Invariant tests (audit 2026-12-24): authority monotonicity,
single-consumption confirm, fail-closed scores, correction wins,
bounded boost.

The first classes are the original example-style checks. The
``*Property`` classes below upgrade them to property/fuzz style:
seeded ``random`` generators (no hypothesis dependency, zero new
deps) draw authorities, scores, risks, slot values, fork counts
and phrasings, stratified by cycling the categorical axes so every
tier is exercised on every run. Every failure message carries the
seed and iteration, so a failing draw reproduces exactly.

Five invariants are locked:
1. authority is monotonic non-increasing across transforms,
   disambiguation, slot fill and backend failure (the only
   upgrades are documented user-evidence grants: an explicit menu
   pick may lift nominate_only, never veto / needs_review);
2. EXECUTE implies grounding: a required enum/bool slot with no
   surface/polarity evidence in the utterance never executes;
3. a confirm_id is single-consumption: replayed or forked copies
   of one pending_confirm execute at most once in total;
4. NaN/inf/out-of-range scores are fail-closed, never direct;
5. an explicit user correction beats stale rule / prior values.
"""
import copy
import math
import random
import unittest
from datetime import datetime

from intentkit import Engine, IntentSpec, SlotSpec, Taxonomy
from intentkit.models import (
    AUTHORITY_LEVELS, Action, Candidate, downgrade_authority)
from intentkit.recognizers.base import (
    DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult,
    normalize_candidates)
from intentkit.recognizers.plugins.common import expand_answers, three_state
from intentkit.authority import cap_authority, grant_unspecified, stamp_direct
from intentkit.grounding import ground_backend_slots


class Backend:
    def __init__(self, *script):
        self.script = list(script)
        self.calls = 0

    def recognize(self, request, taxonomy, restrict_to=None):
        self.calls += 1
        return self.script.pop(0) if self.script else StageResult()


def two_tax(risk="low"):
    return Taxonomy([
        IntentSpec(name="alpha", description="甲", risk=risk),
        IntentSpec(name="beta", description="乙", risk=risk),
    ])


class TestExecuteImpliesDirect(unittest.TestCase):
    def test_non_direct_authority_never_executes_first_turn(self):
        for authority in ("veto", "needs_review", "nominate_only", None):
            with self.subTest(authority=authority):
                backend = Backend(StageResult(candidates=[
                    Candidate("alpha", 0.99, "mock",
                              authority=authority)]))
                # None from a host-installed backend is granted
                # direct for the top candidate only (documented
                # grant); explicit tiers must never execute.
                engine = Engine(two_tax(), recognizer=backend,
                                fast_path=None)
                r = engine.recognize("做甲")
                if authority is None:
                    self.assertEqual(r.action, Action.EXECUTE)
                else:
                    self.assertNotEqual(r.action, Action.EXECUTE)

    def test_execute_result_invariants(self):
        backend = Backend(StageResult(candidates=[
            Candidate("alpha", 0.99, "mock", authority="direct")]))
        engine = Engine(two_tax(), recognizer=backend, fast_path=None)
        r = engine.recognize("做甲")
        self.assertEqual(r.action, Action.EXECUTE)
        cand = next(c for c in r.candidates if c.intent == r.intent)
        self.assertEqual(cand.authority, "direct")
        self.assertTrue(math.isfinite(r.confidence))
        self.assertEqual(r.missing_slots, [])


class TestAuthorityThroughTransforms(unittest.TestCase):
    def _ambiguous(self, authority):
        backend = Backend(StageResult(candidates=[
            Candidate("alpha", 0.90, "mock", authority=authority),
            Candidate("beta", 0.86, "mock")]))
        engine = Engine(two_tax(), recognizer=backend, fast_path=None)
        return engine, engine.recognize("处理")

    def test_veto_never_executes_via_menu(self):
        engine, r1 = self._ambiguous("veto")
        self.assertNotEqual(r1.action, Action.EXECUTE)
        if r1.action == Action.CLARIFY:
            r2 = engine.recognize("1", state=copy.deepcopy(r1.next_state))
            self.assertFalse(r2.action == Action.EXECUTE
                             and r2.intent == "alpha")

    def test_needs_review_menu_then_confirm_then_execute_once(self):
        engine, r1 = self._ambiguous("needs_review")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = engine.recognize("1", state=copy.deepcopy(r1.next_state))
        self.assertEqual(r2.action, Action.CONFIRM)
        r3 = engine.recognize("确认", state=copy.deepcopy(r2.next_state))
        self.assertEqual(r3.action, Action.EXECUTE)
        r4 = engine.recognize("确认", state=copy.deepcopy(r2.next_state))
        self.assertNotEqual(r4.action, Action.EXECUTE)

    def test_needs_review_slot_fill_still_confirms(self):
        tax = Taxonomy([IntentSpec(
            name="book", description="订", risk="low",
            slots=[SlotSpec("city", required=True,
                            choices=["北京", "上海"])])])
        backend = Backend(StageResult(candidates=[
            Candidate("book", 0.95, "mock", authority="needs_review")]))
        engine = Engine(tax, recognizer=backend, fast_path=None)
        r1 = engine.recognize("订票")
        self.assertEqual(r1.action, Action.CLARIFY)
        r2 = engine.recognize("上海", state=copy.deepcopy(r1.next_state))
        self.assertEqual(r2.action, Action.CONFIRM)
        self.assertEqual(r2.slots.get("city"), "上海")

    def test_runner_up_reruns_policy_not_inherits(self):
        # Backend top disallowed: runner-up re-runs full policy.
        # Low confidence must not execute; high confidence may,
        # via policy bars -- not via inherited direct verdict.
        for conf, expected in ((0.30, False), (0.98, True)):
            backend = Backend(StageResult(candidates=[
                Candidate("alpha", 0.99, "mock"),
                Candidate("beta", conf, "mock")]))
            engine = Engine(two_tax(), recognizer=backend,
                            fast_path=None)
            r = engine.recognize("处理", allowed_intents=["beta"])
            self.assertEqual(r.action == Action.EXECUTE, expected)


class TestConfirmSingleConsumption(unittest.TestCase):
    def test_low_risk_needs_review_fork_executes_once(self):
        backend = Backend(StageResult(candidates=[
            Candidate("alpha", 0.95, "mock", authority="needs_review")]))
        engine = Engine(two_tax(), recognizer=backend, fast_path=None)
        r1 = engine.recognize("做甲")
        self.assertEqual(r1.action, Action.CONFIRM)
        # Unclear reply re-asks: fork point.
        r2 = engine.recognize("嗯嗯嗯", state=copy.deepcopy(r1.next_state))
        states = [copy.deepcopy(r1.next_state)]
        if r2.action == Action.CONFIRM:
            states.append(copy.deepcopy(r2.next_state))
        executes = sum(
            engine.recognize("确认", state=s).action == Action.EXECUTE
            for s in states)
        self.assertEqual(executes, 1)


class TestFailClosedScores(unittest.TestCase):
    def test_invalid_candidate_scores_dropped(self):
        for bad in (math.nan, math.inf, -math.inf, -0.1, 1.1, 5.0):
            with self.subTest(bad=bad):
                out = normalize_candidates(
                    [Candidate("alpha", bad, "mock"),
                     Candidate("beta", 0.5, "mock")])
                self.assertEqual([c.intent for c in out], ["beta"])

    def test_three_state_non_finite_is_low(self):
        for top, second in ((math.nan, 0.1), (math.inf, 0.1),
                            (0.99, math.nan)):
            self.assertEqual(
                three_state(top, second, direct_threshold=0.85,
                            gray_threshold=0.4, direct_margin=0.15),
                LOW_CONFIDENCE)


class TestBoostBounded(unittest.TestCase):
    def test_boost_pool_bounded_for_any_taxonomy_size(self):
        for n in (20, 50, 200):
            with self.subTest(n=n):
                tax = Taxonomy([
                    IntentSpec(name=f"tool_{i}", description=f"工具{i}",
                               keywords=["查询"])
                    for i in range(n)])

                class Coarse:
                    def recognize(self, request, taxonomy):
                        return StageResult(
                            candidates=[Candidate(f"tool_{i}", 0.9 - i * 0.01,
                                                  "coarse")
                                        for i in range(8)],
                            decision=GRAY_ZONE)

                seen = {}

                class BackendCapture:
                    def recognize(self, request, taxonomy,
                                  restrict_to=None, _seen=seen):
                        _seen["restrict"] = list(restrict_to or [])
                        return StageResult(candidates=[
                            Candidate("unknown", 0.9, "mock")])

                engine = Engine(tax, recognizer=BackendCapture(),
                                coarse_retriever=Coarse())
                engine.recognize("查询一下")
                self.assertLessEqual(len(seen["restrict"]), 16)


# ---------------------------------------------------------------------------
# Property / fuzz invariants (seeded random, zero new dependencies)
# ---------------------------------------------------------------------------

# Weaker = larger rank. None / junk authority is unspecified and the
# policy treats it as nominate_only, so it ranks there.
_RANK = {name: i for i, name in enumerate(AUTHORITY_LEVELS)}


def _rank(authority):
    return _RANK.get(authority, _RANK["nominate_only"])


def _bad_score(rng):
    return rng.choice([
        math.nan, math.inf, -math.inf,
        -rng.uniform(0.001, 100.0), 1.0 + rng.uniform(0.001, 100.0),
        True, False, "0.99", None,
    ])


class _FailingBackend:
    def recognize(self, request, taxonomy, restrict_to=None):
        raise RuntimeError("backend down")


class _EmptyBackend:
    def recognize(self, request, taxonomy, restrict_to=None):
        return StageResult()


class TestAuthorityMonotonicProperty(unittest.TestCase):
    """Invariant 1: transforms / disambiguation / slot fill /
    backend failure never raise authority."""

    def test_downgrade_authority_is_weaker_of_two(self):
        rng = random.Random(20261224)
        pool = [*AUTHORITY_LEVELS, None, "junk", "", "DIRECT"]
        for i in range(1000):
            current, cap = rng.choice(pool), rng.choice(pool)
            out = downgrade_authority(current, cap)
            msg = f"seed=20261224 iter={i} current={current!r} cap={cap!r}"
            self.assertIn(out, AUTHORITY_LEVELS, msg)
            # Exactly the weaker of the two: never above either side.
            self.assertEqual(_rank(out),
                             max(_rank(current), _rank(cap)), msg)
            # Idempotent: capping again cannot move it either way.
            self.assertEqual(downgrade_authority(out, cap), out, msg)

    def test_normalize_never_upgrades_authority(self):
        rng = random.Random(101)
        pool = [*AUTHORITY_LEVELS, None, "junk", "DIRECT", 1]
        for i in range(500):
            cands = [Candidate(f"t{j}", rng.random(), "mock",
                               authority=rng.choice(pool))
                     for j in range(rng.randint(1, 8))]
            out = {c.intent: c for c in normalize_candidates(cands)}
            for cand in cands:
                msg = f"seed=101 iter={i} in={cand.authority!r}"
                got = out[cand.intent].authority
                if cand.authority in AUTHORITY_LEVELS:
                    self.assertEqual(got, cand.authority, msg)
                elif cand.authority is None:
                    self.assertIsNone(got, msg)
                else:  # explicit junk caps at nominate_only
                    self.assertEqual(got, "nominate_only", msg)

    def test_stamp_grant_cap_transforms_never_upgrade_explicit(self):
        # The three engine transforms that touch authority, fuzzed
        # directly: stamp/grant may only lift None -> direct (one
        # candidate at most); cap may only lower.
        rng = random.Random(102)
        pool = [*AUTHORITY_LEVELS, None]
        for i in range(500):
            cands = [Candidate(f"t{j}", rng.random(), "mock",
                               authority=rng.choice(pool))
                     for j in range(rng.randint(1, 6))]
            msg = f"seed=102 iter={i} in={[c.authority for c in cands]}"
            for transform in (
                    lambda cs: stamp_direct(cs, "prop"),
                    lambda cs: grant_unspecified(cs, "prop")):
                out = transform(copy.deepcopy(cands))
                lifted = 0
                for before, after in zip(cands, out, strict=False):
                    if before.authority is not None:
                        self.assertEqual(after.authority,
                                         before.authority, msg)
                    elif after.authority == "direct":
                        lifted += 1
                    else:
                        self.assertIsNone(after.authority, msg)
                self.assertLessEqual(lifted, 1, msg)
            cap = rng.choice(AUTHORITY_LEVELS)
            for before, after in zip(
                    cands, cap_authority(
                        copy.deepcopy(cands), cap, "prop"), strict=False):
                self.assertGreaterEqual(_rank(after.authority),
                                        _rank(before.authority), msg)
                self.assertGreaterEqual(_rank(after.authority),
                                        _rank(cap), msg)

    def test_first_turn_explicit_non_direct_never_executes(self):
        rng = random.Random(103)
        tiers = ["veto", "needs_review", "nominate_only"]
        for i in range(240):
            authority = tiers[i % len(tiers)]
            risk = ("low", "high")[i % 2]
            top = rng.uniform(0.45, 1.0)
            runner = max(0.0, top - rng.uniform(0.0, 0.5))
            backend = Backend(StageResult(candidates=[
                Candidate("alpha", top, "mock", authority=authority),
                Candidate("beta", runner, "mock")]))
            engine = Engine(two_tax(risk=risk), recognizer=backend,
                            fast_path=None)
            r = engine.recognize(rng.choice(["做甲", "处理一下", "甲"]))
            msg = (f"seed=103 iter={i} authority={authority} "
                   f"risk={risk} top={top:.3f} runner={runner:.3f}")
            self.assertNotEqual(r.action, Action.EXECUTE, msg)
            cand = next((c for c in r.candidates
                         if c.intent == "alpha"), None)
            if cand is not None:
                self.assertEqual(cand.authority, authority, msg)

    def test_disambiguation_never_launders_veto_or_needs_review(self):
        # Ambiguous pair; one side carries the tier under test.
        # Picking from the menu is user evidence: it may lift
        # nominate_only to execute, but veto is terminal (never
        # even offered) and needs_review still owes a confirm.
        rng = random.Random(104)
        tiers = [*AUTHORITY_LEVELS, None]
        for i in range(240):
            authority = tiers[i % len(tiers)]
            carrier = ("alpha", "beta")[(i // len(tiers)) % 2]
            pick_carrier = (i // (2 * len(tiers))) % 2 == 0
            top = rng.uniform(0.80, 0.94)
            runner = top - rng.uniform(0.01, 0.07)  # ambiguous gap
            auth = {"alpha": None, "beta": None}
            auth[carrier] = authority
            if carrier == "beta" and authority != "veto":
                auth["alpha"] = "direct"
            backend = Backend(StageResult(candidates=[
                Candidate("alpha", top, "mock", authority=auth["alpha"]),
                Candidate("beta", runner, "mock",
                          authority=auth["beta"])]))
            engine = Engine(two_tax(), recognizer=backend,
                            fast_path=None)
            r1 = engine.recognize("处理")
            picked = carrier if pick_carrier else (
                "beta" if carrier == "alpha" else "alpha")
            msg = (f"seed=104 iter={i} authority={authority} "
                   f"carrier={carrier} picked={picked} top={top:.3f}")
            if authority == "veto" and carrier == "alpha":
                # Vetoed top: no menu, no execute, ever.
                self.assertNotEqual(r1.action, Action.EXECUTE, msg)
                continue
            if authority == "veto":  # carrier == beta, alpha direct
                # Vetoed runner-up is not an option; alpha decides
                # alone and the vetoed intent never executes.
                self.assertEqual(r1.action, Action.EXECUTE, msg)
                self.assertEqual(r1.intent, "alpha", msg)
                continue
            self.assertEqual(r1.action, Action.CLARIFY, msg)
            reply = rng.choice(
                ["1", "alpha"] if picked == "alpha" else ["2", "beta"])
            r2 = engine.recognize(reply,
                                  state=copy.deepcopy(r1.next_state))
            if picked == carrier and authority == "needs_review":
                self.assertEqual(r2.action, Action.CONFIRM, msg)
                r3 = engine.recognize(
                    "确认", state=copy.deepcopy(r2.next_state))
                self.assertEqual(r3.action, Action.EXECUTE, msg)
                self.assertEqual(r3.intent, carrier, msg)
            else:
                self.assertEqual(r2.action, Action.EXECUTE, msg)
                self.assertEqual(r2.intent, picked, msg)

    def test_slot_fill_never_launders_veto_or_needs_review(self):
        rng = random.Random(105)
        tiers = [*AUTHORITY_LEVELS, None]
        cities = ["北京", "上海", "广州"]
        for i in range(160):
            authority = tiers[i % len(tiers)]
            risk = ("low", "high")[(i // len(tiers)) % 2]
            city = rng.choice(cities)
            tax = Taxonomy([IntentSpec(
                name="book", description="订", risk=risk,
                slots=[SlotSpec("city", required=True,
                                choices=cities)])])
            backend = Backend(StageResult(candidates=[
                Candidate("book", rng.uniform(0.8, 1.0), "mock",
                          authority=authority)]))
            engine = Engine(tax, recognizer=backend, fast_path=None)
            r1 = engine.recognize("订票")
            msg = (f"seed=105 iter={i} authority={authority} "
                   f"risk={risk} city={city}")
            if authority == "veto":
                self.assertEqual(r1.action, Action.FALLBACK, msg)
                continue
            self.assertEqual(r1.action, Action.CLARIFY, msg)
            r2 = engine.recognize(city,
                                  state=copy.deepcopy(r1.next_state))
            self.assertEqual(r2.slots.get("city"), city, msg)
            if authority == "needs_review" or risk == "high":
                # Filling the slot is not the owed confirm.
                self.assertEqual(r2.action, Action.CONFIRM, msg)
                r3 = engine.recognize(
                    "确认", state=copy.deepcopy(r2.next_state))
                self.assertEqual(r3.action, Action.EXECUTE, msg)
            else:
                self.assertEqual(r2.action, Action.EXECUTE, msg)

    def test_backend_failure_only_downgrades(self):
        # Coarse candidate survives a dead/empty main backend, but
        # capped at nominate_only: it may ask, never execute, and
        # weaker tiers (needs_review/veto) stay exactly as weak.
        rng = random.Random(106)
        tiers = [*AUTHORITY_LEVELS, None]
        for i in range(160):
            authority = tiers[i % len(tiers)]
            backend = (_FailingBackend() if i % 2 else _EmptyBackend())

            class Coarse:
                def recognize(self, request, taxonomy,
                              _authority=authority):
                    return StageResult(
                        candidates=[Candidate(
                            "alpha", rng.uniform(0.5, 0.99), "coarse",
                            authority=_authority)],
                        decision=GRAY_ZONE)

            engine = Engine(two_tax(), recognizer=backend,
                            coarse_retriever=Coarse(), fast_path=None)
            r = engine.recognize("做甲")
            msg = f"seed=106 iter={i} authority={authority}"
            self.assertNotEqual(r.action, Action.EXECUTE, msg)
            cand = next((c for c in r.candidates
                         if c.intent == "alpha"), None)
            self.assertIsNotNone(cand, msg)
            self.assertEqual(
                cand.authority,
                downgrade_authority(authority, "nominate_only"), msg)
            self.assertGreaterEqual(_rank(cand.authority),
                                    _rank(authority), msg)


def _grounding_taxonomy():
    return Taxonomy([IntentSpec(
        name="book", description="办理", keywords=["办理"],
        slots=[
            SlotSpec("cabin", type="enum", required=True,
                     choices=["economy", "business"],
                     choice_aliases={"economy": ["经济舱"],
                                     "business": ["商务舱"]}),
            SlotSpec("enabled", type="boolean", required=True),
        ])])


class TestExecuteImpliesGroundingProperty(unittest.TestCase):
    """Invariant 2: EXECUTE implies every required enum/bool slot
    is grounded in what the user actually said."""

    def test_ground_backend_slots_drops_ungrounded_enum_bool(self):
        rng = random.Random(201)
        spec = _grounding_taxonomy().get("book")
        aliases = {"economy": "经济舱", "business": "商务舱"}
        neutral = ["帮我办理一下", "处理这个请求", "麻烦看一下",
                   "先登记", "就这样吧"]
        for i in range(600):
            cabin = rng.choice(list(aliases))
            other = "business" if cabin == "economy" else "economy"
            enabled = rng.random() < 0.5
            scenario = i % 6
            if scenario == 0:      # no evidence at all
                text = rng.choice(neutral)
                slots = {"cabin": cabin, "enabled": enabled}
                raw = {}
                targets = ["cabin", "enabled"]
            elif scenario == 1:    # negated enum mention
                text = f"不要{aliases[cabin]}"
                slots, raw, targets = {"cabin": cabin}, {}, ["cabin"]
            elif scenario == 2:    # raw grounds the *other* choice
                text = f"我要{aliases[other]}"
                slots = {"cabin": cabin}
                raw = {"cabin": aliases[other]}
                targets = ["cabin"]
            elif scenario == 3:    # polarity word for opposite value
                text = "关闭" if enabled else "开启"
                slots, raw, targets = {"enabled": enabled}, {}, ["enabled"]
            elif scenario == 4:    # negated switch word, wrong value
                text = "不要开启" if enabled else "不要关闭"
                slots, raw, targets = {"enabled": enabled}, {}, ["enabled"]
            else:                  # code/raw never said by the user
                text = rng.choice(neutral)
                slots = {"cabin": cabin, "enabled": enabled}
                raw = {"cabin": aliases[cabin],
                       "enabled": "开启" if enabled else "关闭"}
                targets = ["cabin", "enabled"]
            kept, _raw, dropped = ground_backend_slots(
                spec, slots, raw, text)
            msg = (f"seed=201 iter={i} scenario={scenario} "
                   f"text={text!r} slots={slots} raw={raw}")
            for target in targets:
                self.assertNotIn(target, kept, msg)
                self.assertIn(target, dropped, msg)
        # Positive control: grounded values are kept (the gate is
        # evidence, not a blanket refusal).
        for i in range(120):
            cabin = rng.choice(list(aliases))
            enabled = rng.random() < 0.5
            text = (f"{aliases[cabin]}，"
                    f"{'开启' if enabled else '关闭'}")
            kept, _raw, dropped = ground_backend_slots(
                spec, {"cabin": cabin, "enabled": enabled}, {}, text)
            msg = f"seed=201 pos iter={i} text={text!r}"
            self.assertEqual(kept, {"cabin": cabin,
                                    "enabled": enabled}, msg)
            self.assertEqual(dropped, [], msg)

    def test_engine_never_executes_ungrounded_required_slots(self):
        # Strongest possible backend claim (direct, ~1.0) still
        # cannot execute on hallucinated enum/bool values.
        rng = random.Random(202)
        aliases = {"economy": "经济舱", "business": "商务舱"}
        neutral = ["帮我办理", "处理一下", "麻烦登记"]
        for i in range(240):
            cabin = rng.choice(list(aliases))
            enabled = rng.random() < 0.5
            scenario = i % 4
            if scenario == 0:      # both hallucinated
                text, ungrounded = rng.choice(neutral), ["cabin", "enabled"]
            elif scenario == 1:    # cabin grounded, bool invented
                text = f"办理{aliases[cabin]}"
                ungrounded = ["enabled"]
            elif scenario == 2:    # bool grounded, cabin invented
                text = f"办理，{'开启' if enabled else '关闭'}"
                ungrounded = ["cabin"]
            else:                  # cabin negated, bool contradicted
                # No grounded cabin alternative is offered, so the
                # backend cabin stays ungrounded; the polarity word
                # grounds the *opposite* bool, never the backend's.
                text = (f"不要{aliases[cabin]}，"
                        f"{'关闭' if enabled else '开启'}")
                ungrounded = ["cabin"]
            backend = Backend(StageResult(
                candidates=[Candidate("book", rng.uniform(0.8, 1.0),
                                      "mock", authority="direct")],
                slots={"cabin": cabin, "enabled": enabled}))
            engine = Engine(_grounding_taxonomy(), recognizer=backend,
                            fast_path=None)
            r = engine.recognize(text)
            msg = (f"seed=202 iter={i} scenario={scenario} "
                   f"text={text!r} cabin={cabin} enabled={enabled}")
            self.assertNotEqual(r.action, Action.EXECUTE, msg)
            for name in ungrounded:
                self.assertIn(name, r.missing_slots, msg)
                self.assertNotIn(name, r.slots, msg)
            if scenario == 3:
                self.assertNotEqual(r.slots.get("enabled"), enabled, msg)

    def test_engine_executes_when_enum_bool_grounded(self):
        rng = random.Random(203)
        aliases = {"economy": "经济舱", "business": "商务舱"}
        for i in range(120):
            cabin = rng.choice(list(aliases))
            enabled = rng.random() < 0.5
            text = (f"办理{aliases[cabin]}，"
                    f"{'开启' if enabled else '关闭'}")
            backend = Backend(StageResult(
                candidates=[Candidate("book", rng.uniform(0.8, 1.0),
                                      "mock", authority="direct")],
                slots={"cabin": cabin, "enabled": enabled}))
            engine = Engine(_grounding_taxonomy(), recognizer=backend,
                            fast_path=None)
            r = engine.recognize(text)
            msg = f"seed=203 iter={i} text={text!r}"
            self.assertEqual(r.action, Action.EXECUTE, msg)
            self.assertEqual(r.slots.get("cabin"), cabin, msg)
            self.assertIs(r.slots.get("enabled"), enabled, msg)
            for name in ("cabin", "enabled"):
                self.assertTrue(
                    (r.slot_sources.get(name) or {}).get("source"), msg)


class TestConfirmSingleConsumptionProperty(unittest.TestCase):
    """Invariant 3: one confirm_id, however forked/replayed,
    executes at most once in total."""

    def _pending(self, rng, i):
        risk, authority = [("low", "needs_review"),
                           ("high", "direct"),
                           ("high", "needs_review")][i % 3]
        backend = Backend(StageResult(candidates=[
            Candidate("alpha", rng.uniform(0.8, 0.99), "mock",
                      authority=authority)]))
        engine = Engine(two_tax(risk=risk), recognizer=backend,
                        fast_path=None)
        r1 = engine.recognize("做甲")
        self.assertEqual(r1.action, Action.CONFIRM,
                         f"iter={i} risk={risk} authority={authority}")
        return engine, r1

    @staticmethod
    def _confirm_id(state):
        return (state.get("context", {})
                .get("pending_confirm", {}).get("confirm_id"))

    def test_forked_confirm_states_execute_once_in_total(self):
        rng = random.Random(301)
        unclear = ["嗯", "嗯嗯嗯", "随便", "等一下", "看看再说"]
        confirm_words = ["确认", "确定", "是的", "确认执行"]
        for i in range(160):
            engine, r1 = self._pending(rng, i)
            confirm_id = self._confirm_id(r1.next_state)
            self.assertTrue(confirm_id, f"seed=301 iter={i}")
            # Fork: chain of unclear replies, keeping every
            # intermediate state copy. A weak affirm may itself
            # consume a low-risk confirm; that counts as the one
            # execution and every other copy must then be dead.
            states = [copy.deepcopy(r1.next_state)]
            executes = 0
            state = r1.next_state
            for _ in range(rng.randint(1, 5)):
                r = engine.recognize(rng.choice(unclear),
                                     state=copy.deepcopy(state))
                if r.action == Action.EXECUTE:
                    executes += 1
                    break
                if r.action != Action.CONFIRM:
                    break
                self.assertEqual(self._confirm_id(r.next_state),
                                 confirm_id, f"seed=301 iter={i}")
                states.append(copy.deepcopy(r.next_state))
                state = r.next_state
            rng.shuffle(states)
            for fork in states:
                r = engine.recognize(rng.choice(confirm_words),
                                     state=copy.deepcopy(fork))
                executes += r.action == Action.EXECUTE
            self.assertEqual(
                executes, 1,
                f"seed=301 iter={i} forks={len(states)}")

    def test_replaying_same_confirm_state_executes_once(self):
        rng = random.Random(302)
        for i in range(60):
            engine, r1 = self._pending(rng, i)
            executes = 0
            last = None
            for _ in range(rng.randint(3, 8)):
                last = engine.recognize(
                    "确认", state=copy.deepcopy(r1.next_state))
                executes += last.action == Action.EXECUTE
            msg = f"seed=302 iter={i}"
            self.assertEqual(executes, 1, msg)
            # The post-execute state carries no live confirm either.
            r = engine.recognize(
                "确认", state=copy.deepcopy(last.next_state))
            self.assertNotEqual(r.action, Action.EXECUTE, msg)


class TestFailClosedScoresProperty(unittest.TestCase):
    """Invariant 4: NaN/inf/out-of-range scores never become a
    direct hit or an execute, at any layer that consumes them."""

    def test_normalize_drops_every_invalid_score(self):
        rng = random.Random(401)
        for i in range(800):
            cands, valid = [], {}
            for j in range(rng.randint(1, 10)):
                intent = f"t{j}"
                if rng.random() < 0.5:
                    score = rng.random()
                    valid[intent] = score
                else:
                    score = _bad_score(rng)
                cands.append(Candidate(
                    intent, score, "mock",
                    authority=rng.choice([*AUTHORITY_LEVELS, None])))
            rng.shuffle(cands)
            out = normalize_candidates(cands)
            msg = f"seed=401 iter={i}"
            # Exactly the valid scores survive, best first.
            self.assertEqual([c.intent for c in out],
                             sorted(valid, key=valid.get,
                                    reverse=True), msg)
            for cand in out:
                self.assertTrue(math.isfinite(cand.confidence), msg)
                self.assertTrue(0.0 <= cand.confidence <= 1.0, msg)
                self.assertEqual(cand.confidence, valid[cand.intent],
                                 msg)

    def test_three_state_non_finite_never_direct(self):
        rng = random.Random(402)
        non_finite = [math.nan, math.inf, -math.inf]
        for i in range(800):
            values = [rng.uniform(-2, 2) for _ in range(5)]
            values[rng.randrange(5)] = rng.choice(non_finite)
            top, second, direct_t, gray_t, margin = values
            self.assertEqual(
                three_state(top, second, direct_threshold=direct_t,
                            gray_threshold=gray_t,
                            direct_margin=margin),
                LOW_CONFIDENCE, f"seed=402 iter={i} values={values}")
        # Finite oracle: direct iff both bars clear (raw plugin
        # scores are incomparable, so >1 is legal here; only
        # non-finite is a fault).
        for i in range(800):
            top, second = rng.uniform(-1, 2), rng.uniform(-1, 2)
            direct_t, gray_t = rng.uniform(0, 1.5), rng.uniform(0, 1)
            margin = rng.uniform(0, 0.5)
            if top >= direct_t and top - second >= margin:
                expected = DIRECT_HIT
            elif top >= gray_t:
                expected = GRAY_ZONE
            else:
                expected = LOW_CONFIDENCE
            self.assertEqual(
                three_state(top, second, direct_threshold=direct_t,
                            gray_threshold=gray_t,
                            direct_margin=margin),
                expected, f"seed=402 finite iter={i}")

    def test_expand_tail_filters_invalid_scores(self):
        rng = random.Random(403)
        for i in range(200):
            pairs, valid = [], {}
            for j in range(rng.randint(9, 20)):
                intent = f"t{j}"
                if rng.random() < 0.5:
                    score = rng.random()
                    valid[intent] = score
                else:
                    score = rng.choice(
                        [math.nan, math.inf, -math.inf, "x", None])
                pairs.append((intent, score))
            min_score = rng.choice([rng.random(), math.nan, math.inf])
            payload = expand_answers(pairs, 8, min_score)["expand"]
            msg = f"seed=403 iter={i}"
            for item in payload["tail"]:
                self.assertIn(item["intent"], valid, msg)
                self.assertTrue(math.isfinite(item["score"]), msg)
            if math.isfinite(min_score):
                self.assertEqual(payload["min_score"], min_score, msg)
            else:  # invalid bar fails closed at the maximum
                self.assertEqual(payload["min_score"], 1.0, msg)

    def test_engine_bad_score_never_direct_executes(self):
        # Three entry points for a poisoned score: the main
        # backend, a coarse plugin claiming direct_hit, and a
        # calibrator rewriting scores after the backend.
        rng = random.Random(404)
        for i in range(210):
            path = i % 3
            # Backend/coarse junk goes through StageResult
            # normalization, so any type is fair game there. The
            # calibrator contract is numeric scores, so its path
            # draws numeric faults (NaN/inf/out-of-range/bool).
            bad = (_bad_score(rng) if path < 2 else rng.choice([
                math.nan, math.inf, -math.inf,
                -rng.uniform(0.001, 100.0),
                1.0 + rng.uniform(0.001, 100.0), True, False]))
            msg = f"seed=404 iter={i} path={path} bad={bad!r}"
            if path == 0:
                backend = Backend(StageResult(candidates=[
                    Candidate("alpha", bad, "mock", authority="direct"),
                    Candidate("beta", rng.uniform(0, 0.7), "mock",
                              authority="nominate_only")]))
                engine = Engine(two_tax(), recognizer=backend,
                                fast_path=None)
            elif path == 1:
                class Coarse:
                    def recognize(self, request, taxonomy,
                                  _bad=bad):
                        return StageResult(
                            candidates=[Candidate(
                                "alpha", _bad, "coarse",
                                authority="direct")],
                            decision=DIRECT_HIT)

                tax = Taxonomy(
                    [IntentSpec(name="alpha", description="甲"),
                     IntentSpec(name="beta", description="乙")]
                    + [IntentSpec(name=f"f{j}", description=f"填充{j}")
                       for j in range(9)])
                backend = Backend(StageResult(candidates=[
                    Candidate("unknown", 0.9, "mock")]))
                engine = Engine(tax, recognizer=backend,
                                coarse_retriever=Coarse(),
                                fast_path=None)
            else:
                class Calibrator:
                    def apply(self, cands, _bad=bad):
                        return [Candidate(c.intent, _bad, "cal",
                                          authority="direct")
                                for c in cands]

                backend = Backend(StageResult(candidates=[
                    Candidate("alpha", 0.9, "mock",
                              authority="direct")]))
                engine = Engine(two_tax(), recognizer=backend,
                                fast_path=None,
                                calibrator=Calibrator())
            r = engine.recognize("做甲")
            self.assertNotEqual(r.action, Action.EXECUTE, msg)
            self.assertTrue(math.isfinite(r.confidence), msg)
            for cand in r.candidates:
                self.assertTrue(math.isfinite(cand.confidence), msg)
                self.assertTrue(0.0 <= cand.confidence <= 1.0, msg)


class TestCorrectionWinsProperty(unittest.TestCase):
    """Invariant 5: the user's explicit correction is the value
    that executes; stale rule / frozen prior values never win."""

    _CITIES = ["北京", "上海", "广州", "深圳", "杭州", "成都"]
    _DATES = {"明天": "2026-12-25", "后天": "2026-12-26"}
    _NOW = staticmethod(lambda: datetime(2026, 12, 24, 9, 0))

    def _travel_taxonomy(self, extra_slots=()):
        return Taxonomy([IntentSpec(
            name="travel", description="出行", keywords=["去"],
            slots=[
                SlotSpec("city", required=True, choices=self._CITIES),
                SlotSpec("date", type="date", required=True),
                *extra_slots,
            ])])

    def _old_new(self, rng):
        old_city, new_city = rng.sample(self._CITIES, 2)
        old_date, new_date = rng.sample(list(self._DATES), 2)
        return old_city, new_city, old_date, new_date

    def test_single_turn_correction_beats_stale_rule_values(self):
        rng = random.Random(501)
        templates = [
            "不要去{old}，去{new}，不是{old_d}是{new_d}",
            "改成去{new}，{new_d}，不要去{old}，不是{old_d}",
            "换到{new}，日期改成{new_d}，别去{old}",
        ]
        for i in range(200):
            old, new, old_d, new_d = self._old_new(rng)
            text = templates[i % len(templates)].format(
                old=old, new=new, old_d=old_d, new_d=new_d)
            # Half the draws the backend also returns the corrected
            # grounded values; half it stays silent and rule
            # extraction alone must not bind the negated mentions.
            slots = ({"city": new, "date": self._DATES[new_d]}
                     if i % 2 else {})
            raw = {"city": new, "date": new_d} if slots else {}
            backend = Backend(StageResult(
                candidates=[Candidate(
                    "travel", rng.uniform(0.8, 1.0), "mock",
                    authority=rng.choice(["direct", None]))],
                slots=slots, slots_raw=raw))
            engine = Engine(self._travel_taxonomy(),
                            recognizer=backend, now_fn=self._NOW)
            r = engine.recognize(text)
            msg = f"seed=501 iter={i} text={text!r} backend={bool(slots)}"
            self.assertEqual(r.action, Action.EXECUTE, msg)
            self.assertEqual(r.slots.get("city"), new, msg)
            self.assertEqual(r.slots.get("date"),
                             self._DATES[new_d], msg)

    def test_multiturn_correction_replaces_frozen_prior_slots(self):
        rng = random.Random(502)
        tax = self._travel_taxonomy(extra_slots=[
            SlotSpec("party_size", type="integer", required=True,
                     unit="个人")])
        for i in range(160):
            old, new, old_d, new_d = self._old_new(rng)
            party = rng.randint(1, 9)
            backend = Backend(StageResult(candidates=[
                Candidate("travel", rng.uniform(0.8, 1.0), "mock")]))
            engine = Engine(tax, recognizer=backend, now_fn=self._NOW)
            r1 = engine.recognize(f"去{old}，{old_d}")
            msg = (f"seed=502 iter={i} old={old}/{old_d} "
                   f"new={new}/{new_d} party={party}")
            self.assertEqual(r1.action, Action.CLARIFY, msg)
            self.assertEqual(r1.missing_slots, ["party_size"], msg)
            r2 = engine.recognize(
                f"不要去{old}，去{new}，不是{old_d}是{new_d}，"
                f"{party}个人",
                state=copy.deepcopy(r1.next_state))
            self.assertEqual(r2.action, Action.EXECUTE, msg)
            self.assertEqual(r2.slots.get("city"), new, msg)
            self.assertEqual(r2.slots.get("date"),
                             self._DATES[new_d], msg)
            self.assertEqual(r2.slots.get("party_size"), party, msg)

    def test_bool_correction_beats_stale_switch_word(self):
        rng = random.Random(503)
        cases = [("不要开启开关", False), ("别开启开关", False),
                 ("不要关闭开关", True), ("别关闭开关", True)]
        tax = Taxonomy([IntentSpec(
            name="set_switch", description="开关", keywords=["开关"],
            slots=[SlotSpec("enabled", type="boolean",
                            required=True)])])
        for i in range(120):
            text, expected = cases[i % len(cases)]
            backend = Backend(StageResult(
                candidates=[Candidate(
                    "set_switch", rng.uniform(0.8, 1.0), "mock")],
                slots={"enabled": expected}))
            engine = Engine(tax, recognizer=backend, now_fn=self._NOW)
            r = engine.recognize(text)
            msg = f"seed=503 iter={i} text={text!r}"
            self.assertEqual(r.action, Action.EXECUTE, msg)
            self.assertIs(r.slots.get("enabled"), expected, msg)


if __name__ == "__main__":
    unittest.main()
