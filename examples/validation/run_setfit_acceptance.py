"""Step 4 acceptance: real SetFit artifact through the plugin.

Builds an artifact for one validation scenario from the Step 1
ONNX encoder (models-hf/encoder-measure.onnx) + bge vocab, trains
the logistic head on taxonomy seeds (numpy, offline only), then
measures through SetFitRecognizer itself: four 定稿 scenarios,
single-thread P50 latency, RSS delta, tokenizer equivalence vs
the HF tokenizer, shadow-mode routing identity.

Run: .venv-setfit/bin/python examples/validation/run_setfit_acceptance.py
Writes examples/validation/results-step4/setfit-acceptance.json
(artifact itself goes to /tmp -- 91MB weights never enter the repo).
No LLM calls: three-suite LLM acceptance is NOT rerun here; the
shadow/off identity + Step 1 direct precision are the evidence
that routing cannot degrade until active mode is switched on.
"""
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

from calibrate_setfit import train_head  # noqa: E402
from intentkit import Engine, LLMRecognizer, Taxonomy  # noqa: E402
from intentkit.models import RecognitionRequest  # noqa: E402
from intentkit.recognizers.plugins import (  # noqa: E402
    SetFitRecognizer, WordPieceTokenizer, build_manifest,
    write_artifact)

SCENARIO = "ecommerce"
ARTIFACT = Path("/tmp/intentkit-setfit-artifact")
OUT = ROOT / "examples/validation/results-step4"


def rss_mb():
    return resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024


def main():
    taxonomy = Taxonomy.load(
        ROOT / f"examples/validation/{SCENARIO}/intents.json")
    labels = [s.name for s in taxonomy.all()]
    vocab_src = next((ROOT / "models-hf").rglob("vocab.txt"))
    tokenizer = WordPieceTokenizer.from_file(vocab_src)
    session = ort.InferenceSession(
        str(ROOT / "models-hf/encoder-measure.onnx"),
        providers=["CPUExecutionProvider"])

    def encode(texts):
        vecs = []
        for text in texts:
            ids = tokenizer.encode(text)
            out = session.run(None, {
                "input_ids": [ids],
                "attention_mask": [[1] * len(ids)]})[0]
            vecs.append(out[0])
        return np.array(vecs, dtype=np.float64)

    seeds = [(e, s.name) for s in taxonomy.all()
             for e in (s.examples or [])]
    X = encode([e for e, _ in seeds])
    y = np.array([labels.index(lbl) for _, lbl in seeds])
    W, b = train_head(X, y, len(labels))
    manifest = build_manifest(
        taxonomy, labels, model_version="step4-acceptance",
        router_mode="active", embedding_dim=X.shape[1],
        metrics={"scenario": SCENARIO, "seeds": len(seeds)})
    write_artifact(ARTIFACT, manifest, W.tolist(), b.tolist(),
                   encoder_src=ROOT / "models-hf/encoder-measure.onnx",
                   vocab_src=vocab_src)
    del session, X

    # Tokenizer equivalence vs HF on seed utterances.
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(
        "BAAI/bge-small-zh-v1.5", cache_dir=str(ROOT / "models-hf"))
    sample = [e for e, _ in seeds[:200]]
    mismatches = sum(
        1 for t in sample
        if tokenizer.encode(t) != hf(t)["input_ids"])

    # Fresh recognizer: RSS delta + latency through the plugin.
    base_rss = rss_mb()
    rec = SetFitRecognizer(ARTIFACT)
    probes = sample[:100]
    stage = rec.recognize(
        RecognitionRequest(text=probes[0]), taxonomy)  # warm/load
    lat = []
    decisions = {}
    for text in probes:
        t0 = time.perf_counter()
        stage = rec.recognize(
            RecognitionRequest(text=text), taxonomy)
        lat.append((time.perf_counter() - t0) * 1000)
        decisions[stage.decision] = decisions.get(stage.decision, 0) + 1
    lat.sort()
    peak_rss = rss_mb()

    # Four scenarios, real artifact.
    drifted = Taxonomy.load(
        ROOT / f"examples/validation/{SCENARIO}/intents.json")
    drifted.all()[0].description += "（改版）"
    drift_stage = rec.recognize(
        RecognitionRequest(text=probes[0]), drifted)
    corrupt = SetFitRecognizer("/tmp/intentkit-setfit-missing")
    corrupt_stage = corrupt.recognize(
        RecognitionRequest(text=probes[0]), taxonomy)

    # Shadow identity: engine result with shadow coarse == without.
    def llm(system, user):
        return ('{"candidates": [{"intent": "%s",'
                ' "confidence": 0.9}], "slots": {}}' % labels[0])

    plain = Engine(taxonomy, recognizer=LLMRecognizer(llm))
    shadow = Engine(
        taxonomy, recognizer=LLMRecognizer(llm),
        coarse_retriever=SetFitRecognizer(
            ARTIFACT, router_mode="shadow"))
    shadow_same = all(
        (lambda a, b: (a.intent, a.action) == (b.intent, b.action))(
            plain.recognize(t), shadow.recognize(t))
        for t in probes[:10])

    # Clean-process RSS/latency: this process already holds torch,
    # so the plugin-only delta needs a fresh interpreter.
    probe = subprocess.run(
        [sys.executable, "-c", '''
import sys, resource, time
sys.path.insert(0, "src")
def rss():
    # VmRSS (current), not ru_maxrss: the latter inherits the
    # heavy parent process peak across fork+exec on Linux.
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1])/1024
base = rss()
from intentkit import Taxonomy
from intentkit.models import RecognitionRequest
from intentkit.recognizers.plugins import SetFitRecognizer
tax = Taxonomy.load("examples/validation/ecommerce/intents.json")
rec = SetFitRecognizer("/tmp/intentkit-setfit-artifact")
texts = [e for s in tax.all() for e in s.examples][:100]
rec.recognize(RecognitionRequest(text=texts[0]), tax)
lat = []
for t in texts:
    t0 = time.perf_counter()
    rec.recognize(RecognitionRequest(text=t), tax)
    lat.append((time.perf_counter()-t0)*1000)
lat.sort()
import json
print(json.dumps({"base_mb": round(base), "peak_mb": round(rss()),
  "delta_mb": round(rss()-base), "p50_ms": round(lat[50],1),
  "p95_ms": round(lat[95],1)}))
'''], capture_output=True, text=True, cwd=ROOT)
    clean = json.loads(probe.stdout.strip().splitlines()[-1])

    summary = {
        "scenario": SCENARIO,
        "labels": len(labels),
        "seeds": len(seeds),
        "tokenizer_mismatches_200": mismatches,
        "decisions_on_seeds": decisions,
        "latency_p50_ms": round(lat[len(lat) // 2], 2),
        "latency_p95_ms": round(lat[int(0.95 * len(lat))], 2),
        "rss_base_mb": round(base_rss),
        "rss_peak_mb": round(peak_rss),
        "rss_delta_mb": round(peak_rss - base_rss),
        "hash_drift_decision": drift_stage.decision,
        "hash_drift_status": drift_stage.answers["setfit"]["status"],
        "corrupt_decision": corrupt_stage.decision,
        "corrupt_status": corrupt_stage.answers["setfit"]["status"],
        "shadow_routing_identical": shadow_same,
        "clean_process": clean,
        "artifact": str(ARTIFACT),
        "manifest": manifest,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "setfit-acceptance.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "manifest"}, ensure_ascii=False,
                     indent=2))


if __name__ == "__main__":
    main()
