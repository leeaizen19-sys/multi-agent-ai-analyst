"""
F12 — Observability (Langfuse).
Traces every agent step, tool call, token and cost. Returns an empty
callback list gracefully if no Langfuse keys are set, so the graph still
runs without this optional service.

Usage:
    from observability import get_callbacks
    result = app.invoke(state, config={"callbacks": get_callbacks()})
"""
from config import LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST


def get_callbacks():
    if not (LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY):
        return []  # optional key missing — run untraced
    from langfuse.callback import CallbackHandler

    handler = CallbackHandler(
        public_key=LANGFUSE_PUBLIC_KEY,
        secret_key=LANGFUSE_SECRET_KEY,
        host=LANGFUSE_HOST,
    )
    return [handler]
