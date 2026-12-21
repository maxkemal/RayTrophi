"""Preflight each destructive vegetation test, including standalone invocations."""
from rt_ipc import RtIpcError


def require_clean_draft(q, *, disposable_snapshot=None):
    try:
        draft = q("vegetation.draft")
    except RtIpcError as exc:
        if "Use action=open to start Vegetation Studio." in str(exc):
            return
        raise
    # Only scene tests can explicitly opt into an already backed-up test draft.
    if (disposable_snapshot is not None and draft == disposable_snapshot and
            draft.get("busy") is False and draft.get("focused") is False):
        return
    if (draft.get("species") != "English Oak" or draft.get("parameters") != {} or
            draft.get("undo_count") != 0 or draft.get("redo_count") != 0 or
            draft.get("busy") is not False or draft.get("focused") is not False):
        raise RuntimeError("Vegetation draft in use. Run in a fresh disposable session.")
