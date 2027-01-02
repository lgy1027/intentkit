"""intentkit -- generic intent recognition framework (DESIGN-v1).

Top level exports only the runtime contract: Engine, Taxonomy,
models, recognizer backends/protocols, policy, importer, state.
Internal helpers (snapshot internals, enrich metadata keys,
schema_hash, SessionState) are deliberately NOT
re-exported here; import them from their submodules if needed.
Offline tools (enrich / evaluate / calibration) live in
``intentkit.tools`` and are NOT loaded by ``import intentkit``.
Optional backends live in ``intentkit.recognizers.plugins``;
optional adapters in ``intentkit.adapters``. Neither is exported
here. There are no compatibility aliases or deprecated names:
this is a new project and the current names/formats are the only
ones (v0.3.0 removed every backward-compatibility layer).
"""
from .engine import Engine, NamespaceNotFoundError
from .feedback import (
    AsyncJsonlLogSink, LogSink, MaskFn, Outcome, default_mask)
from .importer import import_tools, normalize_intent_name, tools_to_taxonomy_dict
from .models import (
    AUTHORITY_DIRECT,
    AUTHORITY_LEVELS,
    AUTHORITY_NEEDS_REVIEW,
    AUTHORITY_NOMINATE_ONLY,
    AUTHORITY_VETO,
    META_IMPORT_WARNINGS,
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
from .snapshot import ReloadError
from .recognizers import (
    AsyncRecognizer,
    Calibrator,
    FastPathRecognizer,
    LLMRecognizer,
    Recognizer,
    RuleRecognizer,
    StageResult,
    cancel_requested,
)
from .state import (
    STATE_VERSION,
    InMemoryReplayGuard,
    ReplayGuard,
)
from .taxonomy import NONE_OF_ABOVE, UNKNOWN, Taxonomy

__version__ = "0.7.0"

__all__ = [
    "AUTHORITY_DIRECT",
    "AUTHORITY_LEVELS",
    "AUTHORITY_NEEDS_REVIEW",
    "AUTHORITY_NOMINATE_ONLY",
    "AUTHORITY_VETO",
    "Action",
    "AsyncJsonlLogSink",
    "AsyncRecognizer",
    "Calibrator",
    "Candidate",
    "DecisionPolicy",
    "Engine",
    "FastPathRecognizer",
    "IntentMetadata",
    "InMemoryReplayGuard",
    "IntentSpec",
    "LLMRecognizer",
    "LogSink",
    "MaskFn",
    "META_IMPORT_WARNINGS",
    "NONE_OF_ABOVE",
    "NamespaceNotFoundError",
    "Outcome",
    "RecognitionRequest",
    "ReloadError",
    "ReplayGuard",
    "RecognitionResult",
    "Recognizer",
    "RuleRecognizer",
    "STATE_VERSION",
    "SlotSpec",
    "StageResult",
    "SubIntentResult",
    "Taxonomy",
    "cancel_requested",
    "TraceStep",
    "UNKNOWN",
    "default_mask",
    "import_tools",
    "normalize_intent_name",
    "tools_to_taxonomy_dict",
]
