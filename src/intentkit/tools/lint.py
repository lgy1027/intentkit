"""Offline taxonomy lint: catch tool-definition collisions before
they become routing errors.

Three checks, all offline, zero runtime cost, zero new deps:

1. Description similarity (pairwise). Default is lexical TF-IDF
   cosine (CJK 2-grams + ASCII words); pass ``embed_fn``
   (list[str] -> list[list[float]], same shape as the embedding
   coarse plugin) for semantic cosine. A boundary tail
   (``【边界】`` / ``边界：`` / ``注意：`` / ``Not for:`` /
   ``Excludes:`` / ``Do not use for:`` to end of description)
   is excluded: it names the neighbours it must NOT be confused
   with, so counting it would punish exactly the descriptions
   that already did the differentiation work. Intent names are
   never concatenated into the TF-IDF text (description only);
   tokens inside the description are left untouched.
2. Missing description / missing examples.
3. Rule-pattern cross-fire, measured not inferred: intent A's
   examples are run against intent B's regexes; a hit is a real
   collision. Identical regex strings shared by two intents are
   reported too. No static regex-intersection analysis.

This is a report, not a gate: it never raises on findings;
conflict findings carry one static boundary suggestion line. ``lint_taxonomy`` returns structured
data; the CLI (``intentkit lint taxonomy.json``) prints text.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from ..taxonomy import Taxonomy

EmbedFn = Callable[[list[str]], list[Sequence[float]]]

_BOUNDARY_TAIL = re.compile(
    r"(?:【边界】|边界\s*[:：]|注意\s*[:：]|Not for\s*:"
    r"|Excludes\s*:|Do not use for\s*:).*\Z",
    re.IGNORECASE | re.DOTALL)
_ASCII_WORD = re.compile(r"[a-z][a-z0-9_]*")
_CJK_RUN = re.compile(r"[一-鿿]+")


@dataclass
class SimilarPair:
    a: str
    b: str
    similarity: float
    shared_terms: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"a": self.a, "b": self.b,
                "similarity": round(self.similarity, 4),
                "shared_terms": list(self.shared_terms)}


@dataclass
class PatternConflict:
    """``example`` belongs to ``example_intent`` but matches a
    rule pattern of ``pattern_intent`` (or, when ``example`` is
    empty, both intents share the identical pattern string)."""
    example_intent: str
    pattern_intent: str
    pattern: str
    example: str = ""

    def to_dict(self) -> dict:
        return {"example_intent": self.example_intent,
                "pattern_intent": self.pattern_intent,
                "pattern": self.pattern, "example": self.example}


@dataclass
class LintReport:
    mode: str                       # "lexical" | "semantic"
    threshold: float
    intent_count: int
    similar_pairs: list[SimilarPair] = field(default_factory=list)
    similar_total: int = 0          # pairs >= threshold, pre top-N cut
    missing_description: list[str] = field(default_factory=list)
    missing_examples: list[str] = field(default_factory=list)
    pattern_conflicts: list[PatternConflict] = field(
        default_factory=list)

    @property
    def warning_count(self) -> int:
        return (self.similar_total + len(self.missing_description)
                + len(self.missing_examples)
                + len(self.pattern_conflicts))

    def to_dict(self) -> dict:
        return {
            "mode": self.mode, "threshold": self.threshold,
            "intent_count": self.intent_count,
            "similar_pairs": [p.to_dict() for p in self.similar_pairs],
            "similar_total": self.similar_total,
            "missing_description": list(self.missing_description),
            "missing_examples": list(self.missing_examples),
            "pattern_conflicts": [c.to_dict()
                                  for c in self.pattern_conflicts],
        }

    def to_text(self) -> str:
        kind = ("语义检查（embed_fn 向量余弦）" if self.mode == "semantic"
                else "词法检查（TF-IDF 余弦，CJK 2-gram + ASCII 词）")
        lines = [f"intentkit lint: {self.intent_count} 个意图，{kind}，"
                 f"相似度阈值 {self.threshold:.2f}"]
        if self.similar_pairs:
            lines.append(
                f"\n描述相似（{self.similar_total} 对 ≥ 阈值，"
                f"只列最严重的 {len(self.similar_pairs)} 对）:")
            for p in self.similar_pairs:
                shared = "、".join(p.shared_terms) or "-"
                lines.append(f"  {p.similarity:.2f}  {p.a} ~ {p.b}"
                             f"  重合词: {shared}")
        if self.missing_description:
            lines.append("\n缺描述: " + ", ".join(
                self.missing_description))
        if self.missing_examples:
            lines.append("缺示例: " + ", ".join(self.missing_examples))
        if self.pattern_conflicts:
            lines.append("\n规则正则交叉命中:")
            for c in self.pattern_conflicts:
                if c.example:
                    lines.append(
                        f"  {c.example_intent} 的示例「{c.example}」"
                        f"命中 {c.pattern_intent} 的正则 {c.pattern!r}")
                else:
                    lines.append(
                        f"  {c.example_intent} 与 {c.pattern_intent} "
                        f"共用同一条正则 {c.pattern!r}")
        if self.similar_pairs or self.pattern_conflicts:
            lines.append(
                "\n建议:为冲突对在描述里补互排边界(写清适用/不适用"
                "与转选对象),可用 tools.suggest_conflict_boundaries"
                " 生成建议文本,人工审后写入。")
        if not self.warning_count:
            lines.append("\n无警告。")
        else:
            lines.append(f"\n共 {self.warning_count} 条警告。")
        return "\n".join(lines)


def _core_description(description: str) -> str:
    """Description minus its boundary differentiation tail."""
    return _BOUNDARY_TAIL.sub("", description)


def _tokens(text: str) -> list[str]:
    lowered = text.lower()
    out = _ASCII_WORD.findall(lowered)
    for run in _CJK_RUN.findall(lowered):
        out.extend(run[i:i + 2] for i in range(len(run) - 1))
    return out


def _tfidf_vectors(docs: list[list[str]]) -> list[dict[str, float]]:
    n = len(docs)
    df = Counter(t for doc in docs for t in set(doc))
    vectors = []
    for doc in docs:
        vec = {t: (1 + math.log(c))
               * (math.log((n + 1) / (df[t] + 1)) + 1)
               for t, c in Counter(doc).items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        vectors.append({t: v / norm for t, v in vec.items()})
    return vectors


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def lint_taxonomy(taxonomy: Taxonomy, embed_fn: Optional[EmbedFn] = None,
                  threshold: Optional[float] = None,
                  top_n: int = 15) -> LintReport:
    """Lint a taxonomy. ``threshold`` defaults to 0.60 lexical /
    0.85 semantic; ``top_n`` caps reported similar pairs (the
    full count stays in ``similar_total``)."""
    specs = taxonomy.all()
    mode = "semantic" if embed_fn is not None else "lexical"
    if threshold is None:
        threshold = 0.85 if embed_fn is not None else 0.60
    report = LintReport(mode=mode, threshold=threshold,
                        intent_count=len(specs))
    report.missing_description = [s.name for s in specs
                                  if not s.description.strip()]
    report.missing_examples = [s.name for s in specs if not s.examples]

    described = [s for s in specs if s.description.strip()]
    cores = [_core_description(s.description) for s in described]
    pairs: list[SimilarPair] = []
    if embed_fn is not None:
        vectors = [list(v) for v in embed_fn(cores)] if cores else []
        token_sets = [set(_tokens(c)) for c in cores]
        for i in range(len(described)):
            for j in range(i + 1, len(described)):
                sim = _cosine(vectors[i], vectors[j])
                if sim >= threshold:
                    shared = sorted(token_sets[i] & token_sets[j])[:8]
                    pairs.append(SimilarPair(described[i].name,
                                             described[j].name,
                                             sim, shared))
    else:
        docs = [_tokens(c) for c in cores]
        vectors = _tfidf_vectors(docs)
        for i in range(len(described)):
            vi = vectors[i]
            for j in range(i + 1, len(described)):
                vj = vectors[j]
                small, big = (vi, vj) if len(vi) <= len(vj) else (vj, vi)
                sim = sum(w * big.get(t, 0.0) for t, w in small.items())
                if sim >= threshold:
                    shared = sorted(
                        (t for t in vi if t in vj),
                        key=lambda t: -(vi[t] * vj[t]))[:8]
                    pairs.append(SimilarPair(described[i].name,
                                             described[j].name,
                                             sim, shared))
    pairs.sort(key=lambda p: -p.similarity)
    report.similar_total = len(pairs)
    report.similar_pairs = pairs[:top_n] if top_n > 0 else pairs

    # Rule patterns: cross-fire measured on real examples, plus
    # identical pattern strings. Patterns were validated at
    # taxonomy load, so compiling here cannot fail on bad regex.
    compiled = {s.name: [re.compile(p) for p in s.patterns]
                for s in specs if s.patterns}
    for owner in specs:
        for other_name, regexes in compiled.items():
            if other_name == owner.name:
                continue
            for example in owner.examples:
                for regex in regexes:
                    if regex.search(example):
                        report.pattern_conflicts.append(PatternConflict(
                            owner.name, other_name,
                            regex.pattern, example))
                        break  # one hit per (example, other intent)
    seen: dict[str, str] = {}
    for spec in specs:
        for pattern in spec.patterns:
            first = seen.setdefault(pattern, spec.name)
            if first != spec.name:
                report.pattern_conflicts.append(PatternConflict(
                    first, spec.name, pattern))
    return report


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="intentkit lint",
        description="离线检查意图定义冲突（描述相似/缺描述示例/"
                    "规则正则交叉命中）")
    parser.add_argument("taxonomy", help="taxonomy JSON 路径")
    parser.add_argument("--threshold", type=float, default=None,
                        help="相似度阈值（词法默认 0.60）")
    parser.add_argument("--top", type=int, default=15,
                        help="最多列出几对相似描述（默认 15）")
    parser.add_argument("--json", action="store_true",
                        help="输出 JSON 而不是文本")
    args = parser.parse_args(argv)
    taxonomy = Taxonomy.load(args.taxonomy)
    report = lint_taxonomy(taxonomy, threshold=args.threshold,
                           top_n=args.top)
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False,
                         indent=2))
    else:
        print(report.to_text())
    return 1 if report.warning_count else 0


if __name__ == "__main__":
    sys.exit(main())
