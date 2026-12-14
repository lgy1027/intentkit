"""Intent groups for two-stage routing (validation fix #4).

A flat 40-intent taxonomy makes every LLM call carry the whole
intent list (~4,000-5,000 prompt tokens at validation scale, the
dominant per-call cost). Groups split the taxonomy into a handful
of semantic clusters so the LLM recognizer can first pick a group
from a slim roster, then pick the intent inside that group with
the full per-intent detail for group members only.

Grouping sources, in order:
  1. ``IntentSpec.group`` -- explicit, author/tool-registry supplied.
     Respected as-is, however unbalanced.
  2. Auto-clustering for intents without a group: deterministic
     agglomerative clustering over name tokens (generic verbs
     dropped), description / keyword / example character bigrams.
     Near-synonym intents land in the same group on purpose: the
     second stage must see the confusable alternatives together
     to apply their boundary descriptions.

This module is pure configuration logic: no model calls, no I/O,
same taxonomy in -> same groups out (ties break on taxonomy
order), so routing behaviour is reproducible and testable offline.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from .models import IntentSpec
from .taxonomy import Taxonomy

# Generic action verbs carry no domain signal for clustering
# (query_order vs query_balance are not similar); the noun tokens
# after them are the domain. Only used for name-token similarity
# and group labels -- description/keyword/example features carry
# non-English taxonomies where names may not split this way.
_VERB_TOKENS = frozenset({
    "query", "get", "list", "search", "create", "delete", "cancel",
    "apply", "book", "set", "check", "view", "manage", "add",
    "remove", "modify", "update", "send", "start", "stop", "turn",
    "open", "close", "make", "find", "show", "edit", "change",
    "record", "submit", "request", "claim", "redeem", "pay", "buy",
    "sell", "order", "transfer", "upload", "download", "explain",
    "summarize", "translate", "write", "draft", "reply", "archive",
    "share", "assign", "complete", "approve", "reject", "schedule",
    "reschedule", "urge", "compare", "report", "file", "reset",
    "rotate", "scale", "restart", "rollback", "deploy", "trigger",
    "merge", "review", "provision", "destroy", "clear", "silence",
    "acknowledge", "escalate", "renew", "freeze", "unfreeze",
    "withdraw", "repay", "exchange", "hail", "rent", "navigate",
    "play", "pause", "switch", "lock", "unlock", "activate", "call",
    "control", "plan", "contact", "run", "execute", "backup",
    "restore", "do", "use", "take", "give",
})

_TOKEN_SPLIT = re.compile(r"[^0-9a-zA-Z]+")
_BIGRAM_STRIP = re.compile(r"[^0-9a-zA-Z\u4e00-\u9fff]")


@dataclass
class IntentGroup:
    """One routing group: a label plus member intent names in
    taxonomy order."""

    name: str
    intents: list[str] = field(default_factory=list)


_STOP_TOKENS = frozenset({"to", "for", "of", "the", "a", "an", "my", "in", "on"})


def _noun_tokens(name: str) -> list[str]:
    tokens = []
    for token in _TOKEN_SPLIT.split(name.lower()):
        if len(token) < 2 or token in _VERB_TOKENS \
                or token in _STOP_TOKENS:
            continue
        # Light singularization so orders/order share a token.
        if len(token) > 3 and token.endswith("s") \
                and not token.endswith("ss"):
            token = token[:-1]
        tokens.append(token)
    return tokens


def _bigrams(text: str) -> Counter:
    flat = _BIGRAM_STRIP.sub("", text.lower())
    return Counter(flat[i:i + 2] for i in range(len(flat) - 1))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(count * b.get(key, 0) for key, count in a.items())
    if not dot:
        return 0.0
    norm_a = math.sqrt(sum(c * c for c in a.values()))
    norm_b = math.sqrt(sum(c * c for c in b.values()))
    return dot / (norm_a * norm_b)


def _features(spec: IntentSpec) -> tuple[Counter, Counter, Counter, Counter]:
    # The enrich boundary clause names the confusable neighbours;
    # strip it so similarity reflects the intent itself, not the
    # list of things it is not.
    description = (spec.description or "").split("【边界】")[0]
    return (
        Counter(_noun_tokens(spec.name)),
        _bigrams(description),
        _bigrams(" ".join(spec.keywords)),
        _bigrams(" ".join(spec.examples[:10])),
    )


def _similarity(a: tuple, b: tuple) -> float:
    return (
        0.35 * _cosine(a[0], b[0])
        + 0.30 * _cosine(a[1], b[1])
        + 0.20 * _cosine(a[2], b[2])
        + 0.15 * _cosine(a[3], b[3])
    )


def _cluster(
    specs: list[IntentSpec], target_size: int, max_size: int,
) -> list[list[int]]:
    """Agglomerative average-linkage clustering into roughly
    ``len(specs) / target_size`` groups, none larger than
    ``max_size`` (the cap wins over the target count: a 16-intent
    group would defeat the prompt saving). Returns member index
    lists into ``specs``. Deterministic: similarity ties break on
    the clusters' earliest member index."""
    n = len(specs)
    if n == 0:
        return []
    target_groups = max(1, math.ceil(n / max(1, target_size)))
    features = [_features(s) for s in specs]
    sim = [
        [_similarity(features[i], features[j]) if i != j else 0.0
         for j in range(n)]
        for i in range(n)
    ]
    clusters: list[list[int]] = [[i] for i in range(n)]

    def average(a: list[int], b: list[int]) -> float:
        return sum(sim[i][j] for i in a for j in b) / (len(a) * len(b))

    while len(clusters) > target_groups:
        best_key = None
        best_pair = None
        for x in range(len(clusters)):
            for y in range(x + 1, len(clusters)):
                if len(clusters[x]) + len(clusters[y]) > max_size:
                    continue
                key = (
                    average(clusters[x], clusters[y]),
                    -min(clusters[x][0], clusters[y][0]),
                    -max(clusters[x][0], clusters[y][0]),
                )
                if best_key is None or key > best_key:
                    best_key, best_pair = key, (x, y)
        if best_pair is None:
            break  # every remaining merge would exceed the cap
        x, y = best_pair
        clusters[x] = sorted(clusters[x] + clusters[y])
        del clusters[y]
    clusters.sort(key=lambda c: c[0])
    return clusters


def _label_for(specs: list[IntentSpec], taken: set[str]) -> str:
    """Semantic-ish group label from the dominant noun token
    (order/reminder/email...); falls back to the first member's
    name. Unique-ified against ``taken``."""
    counts: Counter = Counter()
    first_seen: dict[str, int] = {}
    for spec in specs:
        for token in _noun_tokens(spec.name):
            counts[token] += 1
            first_seen.setdefault(token, len(first_seen))
    if counts:
        label = max(counts, key=lambda t: (counts[t], -first_seen[t]))
    else:
        label = specs[0].name if specs else "group"
    base, suffix = label, 2
    while label in taken:
        label = f"{base}_{suffix}"
        suffix += 1
    taken.add(label)
    return label


def resolve_groups(
    taxonomy: Taxonomy,
    target_size: int = 6,
    max_size: int = 8,
) -> list[IntentGroup]:
    """Groups covering every intent exactly once.

    Explicit ``IntentSpec.group`` values form their groups first
    (first-appearance order, members in taxonomy order); intents
    without a group are auto-clustered among themselves. A small
    ungrouped remainder (<= ``max_size``) stays one group instead
    of being split artificially."""
    specs = taxonomy.all()
    explicit: dict[str, list[IntentSpec]] = {}
    ungrouped: list[IntentSpec] = []
    for spec in specs:
        if spec.group:
            explicit.setdefault(spec.group, []).append(spec)
        else:
            ungrouped.append(spec)

    groups = [
        IntentGroup(name, [s.name for s in members])
        for name, members in explicit.items()
    ]
    if ungrouped:
        taken = set(explicit)
        if explicit and len(ungrouped) <= max_size:
            member_lists = [ungrouped]
        else:
            member_lists = [
                [ungrouped[i] for i in cluster]
                for cluster in _cluster(ungrouped, target_size, max_size)
            ]
        for members in member_lists:
            groups.append(IntentGroup(
                _label_for(members, taken),
                [s.name for s in members],
            ))
    return groups
