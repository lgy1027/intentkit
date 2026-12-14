"""intentkit -- generic intent recognition framework (DESIGN-v1).

Top level exports only the runtime contract: Engine, Taxonomy,
models, recognizer backends/protocols, policy, importer, state.
Offline tools (enrich / evaluate / calibration) live in
``intentkit.tools`` and are NOT loaded by ``import intentkit``.
Optional backends live in ``intentkit.recognizers.plugins``;
optional adapters in ``intentkit.adapters``. Neither is exported
here. There are no compatibility aliases or deprecated names:
this is a new project and the current names/formats are the only
ones (v0.3.0 removed every backward-compatibility layer).
"""
from .engine import Engine
from .feedback import LogSink, MaskFn, Outcome
from .groups import IntentGroup, resolve_groups
from .importer import import_tools, normalize_intent_name, tools_to_taxonomy_dict
from .models import (
    META_ENRICH_BOUNDARY,
    META_ENRICH_SELF_CHECK,
    META_ENRICHED_BY,
    META_IMPORT_WARNINGS,
    META_IMPORTED_FROM_TOOL,
    RULE_FAST_PATH_LEVELS,
    Action,
    Candidate,
    IntentMetadata,
    IntentSpec,
    RecognitionRequest,
    RecognitionResult,
    SlotSpec,
    SubIntentResult,
    TraceStep,
)
from .policy import DecisionPolicy
from .recognizers import (
    AsyncRecognizer,
    Calibrator,
    FastPathRecognizer,
    LLMRecognizer,
    Recognizer,
    RuleRecognizer,
    StageResult,
)
from .state import STATE_VERSION, SessionState
from .taxonomy import UNKNOWN, Taxonomy

__version__ = "0.3.0"

__all__ = [
    "Action",
    "AsyncRecognizer",
    "Calibrator",
    "Candidate",
    "DecisionPolicy",
    "Engine",
    "FastPathRecognizer",
    "IntentGroup",
    "IntentMetadata",
    "IntentSpec",
    "LLMRecognizer",
    "LogSink",
    "MaskFn",
    "META_ENRICH_BOUNDARY",
    "META_ENRICH_SELF_CHECK",
    "META_ENRICHED_BY",
    "RULE_FAST_PATH_LEVELS",
    "META_IMPORT_WARNINGS",
    "META_IMPORTED_FROM_TOOL",
    "Outcome",
    "RecognitionRequest",
    "RecognitionResult",
    "Recognizer",
    "RuleRecognizer",
    "STATE_VERSION",
    "SessionState",
    "SlotSpec",
    "StageResult",
    "SubIntentResult",
    "Taxonomy",
    "TraceStep",
    "UNKNOWN",
    "import_tools",
    "normalize_intent_name",
    "resolve_groups",
    "tools_to_taxonomy_dict",
]
