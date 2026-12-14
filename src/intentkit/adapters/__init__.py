"""OPTIONAL adapters (not core, DESIGN-v1 §9). Thin adapters. None of them import the target framework -- they return
plain callables/dicts shaped the way each framework expects, so the core
stays portable and adapters can be deleted without touching it.
"""
from .dispatch import Dispatcher
from .langgraph import make_async_triage_node, make_router, make_triage_node
from .wsgi import make_wsgi_app

# Note: .mcp is deliberately not imported here so that
# `python3 -m intentkit.adapters.mcp` runs without a RuntimeWarning;
# import it as `from intentkit.adapters.mcp import MCPServer`.
__all__ = [
    "Dispatcher",
    "make_async_triage_node",
    "make_router",
    "make_triage_node",
    "make_wsgi_app",
]
