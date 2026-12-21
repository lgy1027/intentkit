"""Offline tools: enrichment, evaluation, calibration.

Split from the runtime core (architecture audit): importing
``intentkit`` no longer loads these. They depend on the runtime
contract (models/taxonomy/protocols), never the other way round;
evaluation takes an EngineLike protocol, not the concrete Engine.
"""
from .calibration import (
    PlattCalibrator,
    calibration_report,
    collect_pairs,
    expected_calibration_error,
    fit_calibrator,
    fit_platt,
)
from .enrich import (
    EnrichReport,
    GateDecision,
    IntentEnrichReport,
    SyncReport,
    enrich_choice_aliases,
    suggest_conflict_boundaries,
    enrich_taxonomy,
    enrich_taxonomy_async,
    grade_rule_fast_path,
    self_check_enrichment,
    sync_tools,
    sync_tools_async,
)
from .evaluate import (
    EngineLike,
    EvalReport,
    GateReport,
    evaluate,
    evaluate_async,
    load_dataset,
    run_gate,
)
from .lint import (
    LintReport, PatternConflict, SimilarPair, lint_taxonomy)
from .report import ShadowReport, summarize_shadow_logs
from .feedback import (
    ApplyEnrichReport,
    JsonlLogSink,
    MergeReport,
    Suspect,
    annotation_rows,
    apply_enrich_candidates,
    bucket_stats,
    compare_evaluation,
    enrich_candidates,
    export_annotation,
    find_suspects,
    load_log,
    merge_into_dataset,
)

__all__ = [
    "ApplyEnrichReport",
    "EngineLike",
    "EnrichReport",
    "EvalReport",
    "GateReport",
    "GateDecision",
    "IntentEnrichReport",
    "JsonlLogSink",
    "LintReport",
    "MergeReport",
    "PatternConflict",
    "ShadowReport",
    "SimilarPair",
    "lint_taxonomy",
    "PlattCalibrator",
    "Suspect",
    "SyncReport",
    "calibration_report",
    "collect_pairs",
    "annotation_rows",
    "apply_enrich_candidates",
    "bucket_stats",
    "compare_evaluation",
    "enrich_candidates",
    "enrich_choice_aliases",
    "suggest_conflict_boundaries",
    "enrich_taxonomy",
    "enrich_taxonomy_async",
    "evaluate",
    "evaluate_async",
    "grade_rule_fast_path",
    "expected_calibration_error",
    "export_annotation",
    "find_suspects",
    "fit_calibrator",
    "fit_platt",
    "load_dataset",
    "run_gate",
    "load_log",
    "merge_into_dataset",
    "self_check_enrichment",
    "summarize_shadow_logs",
    "sync_tools",
    "sync_tools_async",
]
