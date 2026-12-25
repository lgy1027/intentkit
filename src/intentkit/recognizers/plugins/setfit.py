"""Step 2 coarse plugin: SetFit classifier (Step 4 定稿).

Production shape from the Step 1-3 measurements: a contrastively
fine-tuned bge-small-zh encoder exported to ONNX (91MB weights,
~117MB RSS, P50 ~4ms single-thread CPU) + a logistic-regression
head. The encoder runs on onnxruntime ONLY (optional extra
``intentkit[setfit]``, imported lazily); torch/transformers stay
offline in training. Tokenization is a small pure-Python BERT
WordPiece over the artifact's ``vocab.txt`` and the head is a
float32 binary matvec, so the runtime adds no other dependency
and the default package stays zero-dependency.

Artifact package (immutable, versioned with the tool set)::

    artifact/
      manifest.json   schema_version / model_version / toolset_hash /
                      ordered_tool_ids / thresholds / router_mode /
                      files / metrics
      encoder.onnx    (+ encoder.onnx.data external weights)
      vocab.txt       BERT WordPiece vocabulary
      head.bin        float32 little-endian: W[dim x n_labels]
                      row-major, then bias[n_labels]

``toolset_hash`` binds the artifact to the tool definitions it was
trained for (SHA-256 over sorted tool id + description + parameter
names). At recognize time the live taxonomy hash is compared:
mismatch (tool added/removed/renamed, description or parameter
changed) disables direct hits -- the verdict caps at gray_zone so
the LLM reviews within Top-K, and labels no longer in the taxonomy
are masked out before truncation (deleted-tool logit masking).
``router_mode`` is the rollback switch: ``off`` never loads the
model and returns low_confidence (full-scope LLM, pre-SetFit
behaviour); ``shadow`` computes and logs but returns
low_confidence so routing is untouched; ``active`` routes.
Any load/inference failure degrades to gray_zone with the error in
``answers``/trace -- a broken artifact must never break a turn
(the engine further downgrades empty-candidate gray to
low_confidence full-scope review).

Threshold defaults are the Step 1 calibration point on the
synthetic set (direct >= 0.25 probability + margin >= 0.05 gave
53.5% direct at 0.956 precision; gray floor 0.10). They live in
the manifest and MUST be recalibrated per artifact on real logs;
probabilities are not comparable to embedding cosine / BM25.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import struct
import threading
import time
import unicodedata
from array import array
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Union

from ...feedback import build_router_log_entry, resolve_mask_fn
from ...models import Candidate, RecognitionRequest, TraceStep
from ...taxonomy import Taxonomy
from ..base import DIRECT_HIT, GRAY_ZONE, LOW_CONFIDENCE, StageResult
from .common import (
    TaxonomyIndexCache, clean_query, expand_answers,
    scoped_specs, three_state)

ARTIFACT_SCHEMA_VERSION = 1
ROUTER_MODES = ("off", "shadow", "active")
DEFAULT_THRESHOLDS = {
    "direct_threshold": 0.25,
    "gray_threshold": 0.10,
    "direct_margin": 0.05,
}
_MAX_LEN = 128


def toolset_hash(specs: Iterable) -> str:
    """SHA-256 binding an artifact to its tool definitions.

    Canonical form: tools sorted by id, each as
    ``[tool_id, description, sorted parameter names]``. Examples /
    keywords are deliberately excluded -- they are training data,
    not the contract; changing them does not invalidate a trained
    artifact (same reasoning as schema_hash). Risk tier is also
    excluded, deliberately: risk is host policy, not something the
    model trains on, so re-tiering a tool must not invalidate the
    artifact (hash mismatch forces shadow downgrade / retrain).
    Offline accounting does not need it in the hash either -- each
    router log record freezes ``top1_risk`` at decision time, so
    a later risk change cannot drift old logs' high-risk numbers;
    report bucketing by this hash therefore stays sound across
    risk-only changes."""
    rows = []
    for spec in specs:
        rows.append([
            spec.name,
            spec.description or "",
            sorted(s.name for s in (spec.slots or [])),
        ])
    rows.sort(key=lambda r: r[0])
    blob = json.dumps(rows, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_manifest(taxonomy: Taxonomy, labels: Sequence[str], *,
                   model_version: str,
                   router_mode: str = "shadow",
                   thresholds: Optional[dict] = None,
                   files: Optional[dict] = None,
                   metrics: Optional[dict] = None,
                   embedding_dim: int = 512) -> dict[str, Any]:
    """Manifest dict for a trained artifact (training-side helper)."""
    if router_mode not in ROUTER_MODES:
        raise ValueError(f"router_mode must be one of {ROUTER_MODES}")
    merged = dict(DEFAULT_THRESHOLDS)
    merged.update(thresholds or {})
    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": model_version,
        "toolset_hash": toolset_hash(taxonomy.all()),
        "ordered_tool_ids": list(labels),
        "thresholds": merged,
        "router_mode": router_mode,
        "embedding_dim": int(embedding_dim),
        "files": {
            "encoder": "encoder.onnx",
            "vocab": "vocab.txt",
            "head": "head.bin",
            **(files or {}),
        },
        "metrics": dict(metrics or {}),
    }


def write_artifact(artifact_dir: Union[str, Path], manifest: dict,
                   head_weights: Sequence[Sequence[float]],
                   head_bias: Sequence[float], *,
                   encoder_src: Optional[Union[str, Path]] = None,
                   vocab_src: Optional[Union[str, Path]] = None) -> Path:
    """Write an artifact package (training-side helper).

    ``head_weights`` is [dim][n_labels]; the encoder's external
    ``.data`` sidecar is copied alongside when present. Returns the
    artifact directory. The caller ships the whole directory as one
    immutable unit with the tool definitions it hashes to."""
    out = Path(artifact_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = manifest["ordered_tool_ids"]
    dim = int(manifest.get("embedding_dim") or len(head_weights))
    if len(head_weights) != dim or any(
            len(row) != len(labels) for row in head_weights):
        raise ValueError(
            f"head shape must be [{dim}][{len(labels)}]")
    if len(head_bias) != len(labels):
        raise ValueError("head bias length must match labels")
    flat = array("f")
    for row in head_weights:
        flat.extend(float(v) for v in row)
    flat.extend(float(v) for v in head_bias)
    if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):  # big-endian
        flat.byteswap()
    files = manifest.get("files") or {}
    (out / files.get("head", "head.bin")).write_bytes(flat.tobytes())
    if encoder_src is not None:
        src = Path(encoder_src)
        # Keep the source basename: ONNX external-data references
        # embed the original .data filename inside the graph, so
        # renaming encoder.onnx breaks weight loading.
        dst = out / src.name
        manifest.setdefault("files", {})["encoder"] = src.name
        shutil.copyfile(src, dst)
        sidecar = src.with_name(src.name + ".data")
        if sidecar.exists():
            shutil.copyfile(sidecar, dst.with_name(dst.name + ".data"))
    if vocab_src is not None:
        shutil.copyfile(vocab_src, out / files.get("vocab", "vocab.txt"))
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return out


# ----------------------------------------------------------------------
# Pure-Python BERT WordPiece tokenizer (bge-small-zh vocab)
# ----------------------------------------------------------------------

_CJK = re.compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff"
    r"\u3040-\u30ff\uac00-\ud7af]")


class WordPieceTokenizer:
    """BERT basic+WordPiece tokenization, inference subset.

    Spaces CJK characters and punctuation (BERT convention),
    then greedy longest-match. Case-sensitive with no accent
    stripping, matching bge-small-zh (do_lower_case=False:
    "Hello"/"AB123" -> [UNK] in training too).
    WordPiece with ``##`` continuations; unknown words -> [UNK].
    Matches the transformers tokenizer on the short Chinese
    routing utterances this plugin sees (verified in tests against
    fixed cases; training used the HF tokenizer)."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.unk = vocab.get("[UNK]", 100)
        self.cls = vocab.get("[CLS]", 101)
        self.sep = vocab.get("[SEP]", 102)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "WordPieceTokenizer":
        vocab = {}
        # Split on \n ONLY: vocab tokens may contain Unicode line
        # separators (\u2028 etc.) that str.splitlines() would
        # also split on, shifting every later id by one.
        lines = Path(path).read_text(encoding="utf-8").split("\n")
        for i, token in enumerate(lines):
            token = token.rstrip("\r")
            if token:
                vocab[token] = i
        if "[UNK]" not in vocab:
            raise ValueError(f"vocab {path} has no [UNK]")
        return cls(vocab)

    def _basic(self, text: str) -> list[str]:
        text = unicodedata.normalize("NFC", text)
        spaced = []
        for ch in text:
            if _CJK.match(ch) or unicodedata.category(ch).startswith("P"):
                spaced.append(f" {ch} ")
            elif ch.isspace():
                spaced.append(" ")
            elif unicodedata.category(ch).startswith("C"):
                continue
            else:
                spaced.append(ch)
        return "".join(spaced).split()

    # BERT's max_input_chars_per_word: longer words are [UNK].
    # Without it greedy longest-match is quadratic on a long
    # spaceless token (8000 chars -> ~57s, audit 高15).
    _MAX_WORD_CHARS = 100
    _MAX_TEXT_CHARS = 4096

    def encode(self, text: str, max_len: int = _MAX_LEN) -> list[int]:
        ids = [self.cls]
        for token in self._basic(text[:self._MAX_TEXT_CHARS]):
            if len(token) > self._MAX_WORD_CHARS:
                ids.append(self.unk)
                if len(ids) >= max_len - 1:
                    break
                continue
            start = 0
            pieces = []
            while start < len(token):
                end = len(token)
                piece = None
                while start < end:
                    sub = token[start:end]
                    if start > 0:
                        sub = "##" + sub
                    if sub in self.vocab:
                        piece = sub
                        break
                    end -= 1
                if piece is None:
                    pieces = ["[UNK]"]
                    break
                pieces.append(piece)
                start = end
            ids.extend(self.vocab[p] for p in pieces)
            if len(ids) >= max_len - 1:
                break
        return ids[: max_len - 1] + [self.sep]


# ----------------------------------------------------------------------
# Recognizer
# ----------------------------------------------------------------------

class SetFitRecognizer:
    """Step 2 plugin: ONNX SetFit encoder + logistic head.

    Construct from an artifact directory, or inject
    ``manifest`` + ``encode_fn`` + head weights (tests / custom
    runtimes). ``router_mode`` overrides the manifest. ``log_sink``
    receives one ``router_decision`` entry per call (pair with
    ``AsyncJsonlLogSink`` for non-blocking JSONL reflux); sink
    errors are swallowed. ``mask_fn`` masks logged text
    (default ``default_mask``; ``False`` keeps raw text).
    """

    name = "setfit"

    def __init__(self, artifact_dir: Optional[Union[str, Path]] = None,
                 *, manifest: Optional[dict] = None,
                 encode_fn: Optional[Callable[[str], Sequence[float]]] = None,
                 head_weights: Optional[Sequence[Sequence[float]]] = None,
                 head_bias: Optional[Sequence[float]] = None,
                 router_mode: Optional[str] = None,
                 top_k: int = 8,
                 log_sink: Optional[Callable[[dict], None]] = None,
                 # None = default_mask; False = raw (explicit
                 # opt-in); callable = host mask. Same contract
                 # as Engine(mask_fn=...).
                 mask_fn: Any = None,
                 threads: int = 1):
        if artifact_dir is None and manifest is None:
            raise ValueError("artifact_dir or manifest is required")
        self._dir = Path(artifact_dir) if artifact_dir else None
        self._manifest = manifest
        self._encode_fn = encode_fn
        self._head_w = head_weights
        self._head_b = head_bias
        self._router_mode_override = router_mode
        if router_mode is not None and router_mode not in ROUTER_MODES:
            raise ValueError(f"router_mode must be one of {ROUTER_MODES}")
        self.top_k = max(1, int(top_k))
        self._log_sink = log_sink
        self._mask_fn = resolve_mask_fn(mask_fn)
        self._threads = max(1, int(threads))
        # Lazy load state: (manifest, tokenizer, session, W, b) or
        # ("error", message). One atomic reference swap.
        self._loaded: Any = None
        self._load_lock = threading.Lock()
        # Live toolset_hash cache: hashing every tool definition
        # per request is pure waste while the taxonomy version
        # is unchanged. Key covers taxonomy identity/version;
        # the hash itself covers tool text (name/description/
        # slot names) exactly as toolset_hash defines.
        self._hash_cache = TaxonomyIndexCache()

    def _live_hash(self, taxonomy: Taxonomy) -> str:
        context = ("setfit-toolset-v1",)
        cached = self._hash_cache.lookup(taxonomy, context)
        if cached is not None:
            return cached
        live = toolset_hash(taxonomy.all())
        self._hash_cache.store(taxonomy, context, live)
        return live

    # -- loading ----------------------------------------------------

    def _load(self):
        if self._loaded is not None:
            return self._loaded
        with self._load_lock:
            if self._loaded is not None:
                return self._loaded
            try:
                self._loaded = self._do_load()
            except Exception as exc:  # corrupt artifact -> degrade
                self._loaded = ("error", f"{type(exc).__name__}: {exc}")
            return self._loaded

    def _do_load(self):
        manifest = self._manifest
        if manifest is None:
            manifest = json.loads(
                (self._dir / "manifest.json").read_text(
                    encoding="utf-8"))
        if int(manifest.get("schema_version", 0)) != \
                ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported artifact schema_version "
                f"{manifest.get('schema_version')!r}")
        labels = list(manifest.get("ordered_tool_ids") or [])
        if not labels:
            raise ValueError("manifest has no ordered_tool_ids")
        dim = int(manifest.get("embedding_dim") or 512)
        files = manifest.get("files") or {}
        head_w, head_b = self._head_w, self._head_b
        if head_w is None:
            raw = (self._dir / files.get("head", "head.bin")).read_bytes()
            flat = array("f")
            flat.frombytes(raw)
            if struct.pack("=f", 1.0) != struct.pack("<f", 1.0):
                flat.byteswap()
            expected = dim * len(labels) + len(labels)
            if len(flat) != expected:
                raise ValueError(
                    f"head.bin has {len(flat)} floats, expected "
                    f"{expected} (dim={dim}, labels={len(labels)})")
            head_w = [flat[i * len(labels):(i + 1) * len(labels)]
                      for i in range(dim)]
            head_b = flat[dim * len(labels):]
        tokenizer = session = None
        if self._encode_fn is None:
            tokenizer = WordPieceTokenizer.from_file(
                self._dir / files.get("vocab", "vocab.txt"))
            import onnxruntime as ort  # optional extra, lazy
            opts = ort.SessionOptions()
            # Memory/latency budget (Li: 运行内存要小): single
            # thread by default -- P50 4.1ms measured, and parallel
            # arenas only inflate RSS on a 4-core box.
            opts.intra_op_num_threads = self._threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = \
                ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(
                str(self._dir / files.get("encoder", "encoder.onnx")),
                sess_options=opts,
                providers=["CPUExecutionProvider"])
        return (manifest, tokenizer, session, head_w, head_b)

    @property
    def router_mode(self) -> str:
        if self._router_mode_override:
            return self._router_mode_override
        manifest = self._manifest
        if manifest is None and self._dir is not None:
            # Cheap peek without loading the model: off/shadow must
            # not pay (or fail on) model load. Cached on first read.
            if self._loaded is not None and self._loaded[0] != "error":
                manifest = self._loaded[0]
            else:
                try:
                    manifest = json.loads(
                        (self._dir / "manifest.json").read_text(
                            encoding="utf-8"))
                    self._manifest = manifest
                except Exception:
                    return "active"  # load path will degrade to gray
        mode = (manifest or {}).get("router_mode", "shadow")
        return mode if mode in ROUTER_MODES else "shadow"

    # -- inference --------------------------------------------------

    def _encode(self, loaded, text: str) -> Sequence[float]:
        _manifest, tokenizer, session, _w, _b = loaded
        if self._encode_fn is not None:
            return self._encode_fn(text)
        ids = tokenizer.encode(clean_query(text))
        feeds = {
            "input_ids": [ids],
            "attention_mask": [[1] * len(ids)],
        }
        wanted = {i.name for i in session.get_inputs()}
        feeds = {k: v for k, v in feeds.items() if k in wanted}
        out = session.run(None, feeds)[0]
        vec = out[0]
        return vec.tolist() if hasattr(vec, "tolist") else list(vec)

    def recognize(self, request: RecognitionRequest,
                  taxonomy: Taxonomy) -> StageResult:
        start = time.perf_counter()
        mode = self.router_mode
        live_hash = self._live_hash(taxonomy)
        if mode == "off":
            return self._finish(
                request, LOW_CONFIDENCE, [], mode=mode,
                status="off", live_hash=live_hash,
                manifest_hash=None, hash_match=None,
                start=start, raw_decision=None)
        loaded = self._load()
        if loaded[0] == "error":
            # Model corrupt / missing / onnxruntime absent:
            # degrade to gray (engine: empty gray -> full-scope
            # LLM review), never raise into the turn.
            return self._finish(
                request, GRAY_ZONE, [], mode=mode, status="degraded",
                live_hash=live_hash, manifest_hash=None,
                hash_match=None, start=start, raw_decision=None,
                error=loaded[1])
        manifest, _tok, _sess, head_w, head_b = loaded
        labels = list(manifest["ordered_tool_ids"])
        manifest_hash = manifest.get("toolset_hash")
        hash_match = manifest_hash == live_hash
        try:
            vec = self._encode(loaded, request.text)
            if len(vec) != len(head_w):
                raise ValueError(
                    f"encoder dim {len(vec)} != head dim {len(head_w)}")
            logits = [float(head_b[j]) for j in range(len(labels))]
            for i, v in enumerate(vec):
                if v:
                    row = head_w[i]
                    for j in range(len(labels)):
                        logits[j] += v * row[j]
            peak = max(logits)
            exps = [math.exp(x - peak) for x in logits]
            total = sum(exps) or 1.0
            probs = [e / total for e in exps]
        except Exception as exc:
            return self._finish(
                request, GRAY_ZONE, [], mode=mode, status="degraded",
                live_hash=live_hash, manifest_hash=manifest_hash,
                hash_match=hash_match, start=start, raw_decision=None,
                error=f"{type(exc).__name__}: {exc}",
                model_version=manifest.get("model_version"))
        # Scope crop BEFORE Top-K truncation (plugin contract #1):
        # allowed_intents whitelist + labels deleted from the live
        # taxonomy (logit masking) never reach the candidate list.
        allowed = {s.name for s in scoped_specs(request, taxonomy)}
        ranked = sorted(
            ((probs[j], labels[j]) for j in range(len(labels))
             if labels[j] in allowed),
            reverse=True)
        candidates = [
            Candidate(intent, round(float(p), 6), self.name,
                      f"setfit p={p:.4f}")
            for p, intent in ranked[: self.top_k]]
        thresholds = {**DEFAULT_THRESHOLDS,
                      **(manifest.get("thresholds") or {})}
        top = ranked[0][0] if ranked else 0.0
        second = ranked[1][0] if len(ranked) > 1 else 0.0
        raw_decision = three_state(
            top, second,
            direct_threshold=float(thresholds["direct_threshold"]),
            gray_threshold=float(thresholds["gray_threshold"]),
            direct_margin=float(thresholds["direct_margin"]))
        status = "ok"
        decision = raw_decision
        if not hash_match and decision == DIRECT_HIT:
            # Tool set drifted since training: no direct hits from
            # a stale artifact; LLM reviews within Top-K.
            decision = GRAY_ZONE
            status = "hash_drift"
        elif not hash_match:
            status = "hash_drift"
        if mode == "shadow":
            # Compute + log only; routing untouched (full scope).
            decision = LOW_CONFIDENCE
            status = "shadow" if status == "ok" else status
        return self._finish(
            request, decision, candidates, mode=mode, status=status,
            live_hash=live_hash, manifest_hash=manifest_hash,
            hash_match=hash_match, start=start,
            raw_decision=raw_decision,
            top1_risk=(taxonomy.get(candidates[0].intent).risk
                       if candidates
                       and taxonomy.get(candidates[0].intent)
                       else None),
            model_version=manifest.get("model_version"),
            expand=expand_answers(
                [(intent, p) for p, intent in ranked],
                self.top_k,
                float(thresholds["gray_threshold"]))["expand"])

    def _finish(self, request, decision, candidates, *, mode, status,
                live_hash, manifest_hash, hash_match, start,
                raw_decision, error=None, model_version=None,
                expand=None, top1_risk=None):
        latency_ms = (time.perf_counter() - start) * 1000
        info = {
            "status": status,
            "router_mode": mode,
            "model_version": model_version,
            "toolset_hash": live_hash,
            "manifest_toolset_hash": manifest_hash,
            "hash_match": hash_match,
            "decision": decision,
            "raw_decision": raw_decision,
            "latency_ms": round(latency_ms, 3),
        }
        if error:
            info["error"] = error
        trace = [TraceStep(
            "step2",
            f"setfit status={status} mode={mode} "
            f"decision={decision} raw={raw_decision} "
            f"hash_match={hash_match}"
            + (f" error={error}" if error else ""),
            round(latency_ms, 2))]
        if self._log_sink is not None:
            try:
                self._log_sink(build_router_log_entry(
                    text=request.text, decision=decision,
                    candidates=[{"intent": c.intent,
                                 "confidence": c.confidence}
                                for c in candidates],
                    router_mode=mode, model_version=model_version,
                    toolset_hash=live_hash,
                    manifest_toolset_hash=manifest_hash,
                    hash_match=hash_match, status=status,
                    raw_decision=raw_decision,
                    top1_risk=top1_risk,
                    latency_ms=latency_ms,
                    session_id=(request.metadata or {}).get(
                        "session_id"),
                    mask_fn=self._mask_fn, error=error))
            except Exception:
                pass  # logging must never break recognition
        answers = {"setfit": info}
        if expand is not None:
            answers["expand"] = expand
        return StageResult(candidates=candidates, decision=decision,
                           answers=answers, trace=trace)
