"""Who may use what: public visitors, Claude sessions and the owner.

The hosted app is fully public and has no login. Three kinds of session:

* Visitor (the default): the Ask and FAQ pages, answers from the free
  models (current_tier() == "free"), the visitor quota (console/quota.py),
  and ``?run=<id>`` opens only runs started in this browser session or runs
  whose answer-cache row is pinned (reviewed correct, as on the public FAQ;
  can_view_run). An exact cache hit still renders: its served run is a run
  of this session, and runview.load_run reads the source's record through
  it without a check on the source.
* Claude session: the same pages, but answers come from Claude. The sidebar
  box (render_claude_unlock) takes CLAUDE_ACCESS_PASSWORD; the session
  then skips the visitor limit (Claude has its own daily dollar budget)
  while Claude is ready (models.claude_primary_ready). When today's Claude
  budget is spent or Claude is off the run uses the free models, so the
  quota treats the session as a visitor (run_tier).
* Owner: every page and every write. ``QA_CONSOLE_OWNER=1`` in ``.env``
  (local use, and only while no password is configured: a host with a
  password never trusts the flag, and a warning is logged once), or
  QA_OWNER_PASSWORD typed into the same box (the host). The owner uses
  Claude by default.

Passwords are compared with hmac.compare_digest and never stored, logged or
shown. After UNLOCK_MAX_TRIES wrong passwords the box locks for
UNLOCK_LOCKOUT_S seconds. The count is kept on the server, in the quota
file (quota.VisitorQuota.unlock_lockout: per visitor, plus an app-wide
limit), so a reload or a new session does not reset it; the session keeps
its own count too, which is all there is when the quota file is broken. A
blank or unset password unlocks nothing, so the app fails closed.

Every write handler still calls :func:`require_owner` before it acts, so a
page registered by mistake cannot write. The functions that read the
session take an optional ``state`` mapping (default ``st.session_state``)
so they can be tested with a plain dict.
"""

from __future__ import annotations

import hmac
import logging
import time
from collections.abc import Mapping, MutableMapping
from typing import Any

import streamlit as st

from qa_agent.config import UNLOCK_LOCKOUT_S, UNLOCK_MAX_TRIES, AccessConfig, get_settings

logger = logging.getLogger(__name__)

SESSION_RUNS_KEY = "qa_session_runs"
"""Session state: the run ids started in this browser session (public mode)."""
CLAUDE_UNLOCKED_KEY = "qa_claude_unlocked"
OWNER_UNLOCKED_KEY = "qa_owner_unlocked"
UNLOCK_FAILS_KEY = "qa_unlock_fails"
UNLOCK_UNTIL_KEY = "qa_unlock_locked_until"
UNLOCK_NOTE_KEY = "qa_unlock_note"
VISITOR_ID_KEY = "qa_visitor_id"
# Widget keys of the sidebar box.
UNLOCK_INPUT_KEY = "qa_unlock_password"
UNLOCK_BUTTON_KEY = "qa_unlock_submit"
LOCK_BUTTON_KEY = "qa_lock"

TIERS = ("free", "claude")
# One warning per process when QA_CONSOLE_OWNER=1 is ignored for a password.
_ENV_OWNER_WARNED = False


class OwnerRequired(PermissionError):
    """Raised by :func:`require_owner` when the session is not the owner."""


def _state(state: MutableMapping | None) -> MutableMapping:
    """The given mapping, else st.session_state (a dict when that fails)."""
    if state is not None:
        return state
    try:
        return st.session_state
    except Exception:  # noqa: BLE001 - no session: nothing is unlocked
        return {}


def _get(state: MutableMapping | None, key: str, default: Any = None) -> Any:
    try:
        return _state(state).get(key, default)
    except Exception:  # noqa: BLE001 - any doubt means locked
        return default


def _env_owner() -> bool:
    """True only when ``QA_CONSOLE_OWNER=1`` comes through the settings and
    no password is configured (a host with a password never trusts it)."""
    global _ENV_OWNER_WARNED
    try:
        flag = bool(get_settings().console_owner)
        if flag and unlock_enabled():
            if not _ENV_OWNER_WARNED:
                _ENV_OWNER_WARNED = True
                logger.warning("QA_CONSOLE_OWNER=1 is ignored because an access password is "
                               "configured; unlock owner mode with QA_OWNER_PASSWORD")
            return False
        return flag
    except Exception:  # noqa: BLE001 - any doubt means public
        return False


# --- owner and tier -----------------------------------------------------------------


def is_owner(state: MutableMapping | None = None) -> bool:
    """True for ``QA_CONSOLE_OWNER=1`` or a session unlocked with the owner password."""
    return _env_owner() or _get(state, OWNER_UNLOCKED_KEY) is True


def _owner(state: MutableMapping | None) -> bool:
    """is_owner, called without arguments for the live session (tests may
    replace is_owner with a function that takes none)."""
    return is_owner() if state is None else is_owner(state)


def current_tier(state: MutableMapping | None = None) -> str:
    """"claude" for the owner and Claude-unlocked sessions, else "free"."""
    if _owner(state) or _get(state, CLAUDE_UNLOCKED_KEY) is True:
        return "claude"
    return "free"


def require_owner(action: str = "This action", state: MutableMapping | None = None) -> None:
    """Raise :class:`OwnerRequired` unless the session is the owner.

    Call it first in every write handler (save an answer review, the kill
    switch, save or promote a prompt, run the eval set, ingest, run tests,
    save the profile, build a roadmap)::

        def _save_review(run_id: str) -> None:
            access.require_owner("Saving an answer review")
            ...
    """
    if not _owner(state):
        raise OwnerRequired(
            f"{action} needs owner mode (the owner password, or QA_CONSOLE_OWNER=1 in .env)."
        )


# --- the password -------------------------------------------------------------------


def unlock_enabled(cfg: AccessConfig | None = None) -> bool:
    """True when at least one password is configured."""
    cfg = cfg or AccessConfig.from_env()
    return bool(cfg.claude_password or cfg.owner_password)


def _matches(given: str, secret: str) -> bool:
    """Constant-time compare; a blank secret or a blank guess never matches."""
    if not secret or not given:
        return False
    return hmac.compare_digest(given.encode("utf-8"), secret.encode("utf-8"))


def lockout_remaining(state: MutableMapping | None = None, *, now: float | None = None) -> float:
    """Seconds until the box opens again (0 when it is open)."""
    until = float(_get(state, UNLOCK_UNTIL_KEY) or 0.0)
    now = time.time() if now is None else now
    return max(0.0, until - now)


def try_unlock(password: str, state: MutableMapping | None = None, *,
               now: float | None = None, headers: Mapping[str, Any] | None = None) -> str:
    """Check a typed password and unlock the session.

    Returns "owner" (owner password: owner mode and Claude), "claude"
    (Claude password), "wrong", "locked" (too many wrong tries from this
    session, this visitor or everyone; the password is not checked) or
    "off" (no password configured). The password itself is never stored
    or logged. headers default to the request's (visitor_key).
    """
    cfg = AccessConfig.from_env()
    if not unlock_enabled(cfg):
        return "off"
    s = _state(state)
    now = time.time() if now is None else now
    if lockout_remaining(s, now=now) > 0:
        return "locked"
    visitor = visitor_key(s, headers=headers)
    wait = _server_lockout(visitor, now)
    if wait > 0:
        s[UNLOCK_UNTIL_KEY] = now + wait  # the box shows the wait
        return "locked"
    given = password or ""
    # Both compares always run, so timing says nothing about which matched.
    owner = _matches(given, cfg.owner_password)
    claude = _matches(given, cfg.claude_password)
    if owner or claude:
        s[UNLOCK_FAILS_KEY] = 0
        s[UNLOCK_UNTIL_KEY] = 0.0
        s[CLAUDE_UNLOCKED_KEY] = True
        if owner:
            s[OWNER_UNLOCKED_KEY] = True
        _guard_call("clear_unlock_failures", visitor)
        logger.info("Session unlocked (%s)", "owner" if owner else "claude")
        return "owner" if owner else "claude"
    _guard_call("record_unlock_failure", visitor, now=now)
    fails = int(s.get(UNLOCK_FAILS_KEY) or 0) + 1
    if fails >= UNLOCK_MAX_TRIES:
        s[UNLOCK_UNTIL_KEY] = now + UNLOCK_LOCKOUT_S
        fails = 0
        logger.warning("Unlock box locked for %d s after %d wrong passwords",
                       UNLOCK_LOCKOUT_S, UNLOCK_MAX_TRIES)
    else:
        wait = _server_lockout(visitor, now)
        if wait > 0:
            s[UNLOCK_UNTIL_KEY] = now + wait
    s[UNLOCK_FAILS_KEY] = fails
    return "wrong"


def _guard_call(method: str, *args: Any, **kwargs: Any) -> Any:
    """Call a quota.VisitorQuota method on the quota file; None when the
    file is broken (logged: the session's own count still applies)."""
    from qa_agent.console import quota

    try:
        return getattr(quota.VisitorQuota(), method)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - the session count still locks the box
        logger.warning("Unlock failure count unavailable (%s): %s", method, exc)
        return None


def _server_lockout(visitor: str, now: float) -> float:
    """Seconds this visitor (or everyone) must wait, from the quota file."""
    return float(_guard_call("unlock_lockout", visitor, now=now) or 0.0)


def lock(state: MutableMapping | None = None) -> None:
    """Back to a visitor session: drop the Claude and password-owner unlocks."""
    s = _state(state)
    s[CLAUDE_UNLOCKED_KEY] = False
    s[OWNER_UNLOCKED_KEY] = False


def _on_unlock() -> None:
    """Unlock button callback: check the field, then clear it. Navigation
    is rebuilt on the rerun that follows the callback (app.py reads
    is_owner() first)."""
    password = st.session_state.get(UNLOCK_INPUT_KEY) or ""
    st.session_state[UNLOCK_INPUT_KEY] = ""
    st.session_state[UNLOCK_NOTE_KEY] = try_unlock(password)


def _on_lock() -> None:
    lock()
    st.session_state[UNLOCK_NOTE_KEY] = None


def _minutes(seconds: float) -> int:
    return max(1, int(seconds // 60) + (1 if seconds % 60 else 0))


def render_claude_unlock() -> None:
    """The sidebar box: a password field and Unlock, or "Using Claude" and Lock.

    Nothing renders when no password is configured.
    """
    if not unlock_enabled():
        return
    note = st.session_state.pop(UNLOCK_NOTE_KEY, None)
    with st.sidebar:
        if current_tier() == "claude" and not _env_owner():
            who = "Owner mode. " if is_owner() else ""
            st.caption(f"{who}Using Claude while today's budget lasts.")
            st.button("Lock", key=LOCK_BUTTON_KEY, icon=":material/lock:", on_click=_on_lock)
            return
        if _env_owner():
            return  # local owner: Claude already, nothing to unlock
        wait = lockout_remaining()
        st.caption("Answers come from free models. Enter the password to use Claude.")
        with st.form("qa_unlock_form", border=False):  # a form: Enter unlocks too
            st.text_input("Password", type="password", key=UNLOCK_INPUT_KEY, disabled=wait > 0,
                          autocomplete="current-password")
            st.form_submit_button("Unlock", key=UNLOCK_BUTTON_KEY, icon=":material/key:",
                                  disabled=wait > 0, on_click=_on_unlock)
        if wait > 0:
            st.warning(f"Too many wrong passwords. Try again in {_minutes(wait)} min.")
        elif note == "wrong":
            st.error("That password is not right.")


# --- runs this session may open -----------------------------------------------------


def remember_run(run_id: Any, state: MutableMapping | None = None) -> None:
    """Record a run id as started in this session, so public ``?run=`` may open it."""
    if not run_id:
        return
    s = _state(state)
    runs = s.setdefault(SESSION_RUNS_KEY, [])
    if str(run_id) not in runs:
        runs.append(str(run_id))


def _is_public_run(store: Any, run_id: str) -> bool:
    """answer_cache.is_public_run(pinned_only=True), imported lazily: only a
    pinned row (an answer the owner reviewed correct, listed on the public
    FAQ) makes a run public; another visitor's unpinned question stays
    private. Any failure means no."""
    try:
        from qa_agent.evidence import answer_cache

        return bool(answer_cache.is_public_run(store, run_id, pinned_only=True))
    except Exception as exc:  # noqa: BLE001 - a missing or broken cache shows nothing
        logger.debug("is_public_run(%s) unknown: %s", run_id, exc)
        return False


def can_view_run(store: Any, run_id: Any, state: MutableMapping | None = None) -> bool:
    """Whether this session may open ``run_id``: always for the owner; else a
    run started in this session (a served cache hit included), or the source
    of a pinned answer-cache row (_is_public_run)."""
    if not run_id:
        return False
    if _owner(state):
        return True
    if str(run_id) in (_get(state, SESSION_RUNS_KEY) or []):
        return True
    return _is_public_run(store, str(run_id))


def allow_run(run_id: Any, state: MutableMapping | None = None) -> bool:
    """can_view_run against the configured store (older name, no store argument)."""
    if not run_id:
        return False
    if _owner(state) or str(run_id) in (_get(state, SESSION_RUNS_KEY) or []):
        return True
    try:
        from qa_agent.console import runs

        store = runs.resources().store
    except Exception:  # noqa: BLE001 - no store: only session runs
        return False
    return can_view_run(store, run_id, state)


# --- the visitor quota --------------------------------------------------------------


def _headers() -> Mapping[str, Any]:
    try:
        return st.context.headers or {}
    except Exception:  # noqa: BLE001 - no request (tests, bare mode)
        return {}


def visitor_key(state: MutableMapping | None = None, *,
                headers: Mapping[str, Any] | None = None) -> str:
    """quota.visitor_key for this request: the address the trusted proxy
    forwarded, else the one shared anonymous visitor (never a per-session
    id, which a reload would reset). ``state`` is kept for callers."""
    from qa_agent.console import quota

    return quota.visitor_key(_headers() if headers is None else headers)


def _claude_ready() -> bool:
    """models.claude_primary_ready(); False when it cannot be told."""
    try:
        from qa_agent.models import claude_primary_ready

        return bool(claude_primary_ready())
    except Exception as exc:  # noqa: BLE001 - any doubt means the free models
        logger.debug("Claude readiness unknown: %s", exc)
        return False


def run_tier(state: MutableMapping | None = None) -> str:
    """The tier a new run from this session really uses, for the quota:
    current_tier, except that a Claude session runs on the free models
    (and so counts as "free") while Claude is not ready (today's budget
    spent, or Claude off)."""
    tier = current_tier(state)
    if tier == "claude" and not _claude_ready():
        return "free"
    return tier


def _quota_tier(state: MutableMapping | None) -> str:
    """The tier the quota counts: the owner's own (never limited), else run_tier."""
    return current_tier(state) if _owner(state) else run_tier(state)


def quota_status(state: MutableMapping | None = None, *,
                 headers: Mapping[str, Any] | None = None) -> Any:
    """quota.QuotaStatus for a new question from this session now: .allowed,
    .reason, .remaining_hour, .remaining_day. The owner, and Claude sessions
    while Claude is ready, skip the visitor limit; a Claude session on the
    free models has both limits (run_tier). A broken quota file allows the
    question (logged)."""
    from qa_agent.console import quota

    tier = _quota_tier(state)
    exempt = _owner(state) or tier == "claude"
    try:
        return quota.VisitorQuota().status(visitor_key(state, headers=headers), tier=tier,
                                           exempt=exempt)
    except Exception as exc:  # noqa: BLE001 - a broken quota file must not stop every answer
        logger.warning("Visitor quota unknown, allowing the question: %s", exc)
        return quota.QuotaStatus(True, None, None, None)


INPUT_REFUSAL_KINDS = frozenset({"length", "language"})
"""Pre-model refusal kinds counted in the visitor's hourly quota
(input_refusal_status); a crisis refusal never is (refusal_allowed)."""


def input_refusal_status(state: MutableMapping | None = None, *,
                         headers: Mapping[str, Any] | None = None) -> Any:
    """quota.QuotaStatus for a question refused for its length or language:
    the visitor's hourly limit only (shared with real questions; the free
    models' day limit does not apply). The owner, and Claude sessions while
    Claude is ready, skip it. A broken quota file allows it (logged)."""
    from qa_agent.console import quota

    exempt = _owner(state) or _quota_tier(state) == "claude"
    try:
        return quota.VisitorQuota().status(visitor_key(state, headers=headers),
                                           tier=quota.INPUT_REFUSAL_TIER, exempt=exempt)
    except Exception as exc:  # noqa: BLE001 - a broken quota file must not hide the notice
        logger.warning("Visitor quota unknown, allowing the refused question: %s", exc)
        return quota.QuotaStatus(True, None, None, None)


def record_input_refusal(*, state: MutableMapping | None = None,
                         headers: Mapping[str, Any] | None = None) -> None:
    """Count one length or language refusal in this visitor's hour."""
    from qa_agent.console import quota

    try:
        quota.VisitorQuota().record(visitor_key(state, headers=headers), tier=quota.INPUT_REFUSAL_TIER)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record a refused question in the visitor quota: %s", exc)


def refusal_allowed(state: MutableMapping | None = None, *,
                    headers: Mapping[str, Any] | None = None) -> bool:
    """May a crisis question (or another refusal outside INPUT_REFUSAL_KINDS)
    be recorded as a run (quota.REFUSALS_PER_HOUR per visitor)? The owner
    always may; a broken quota file allows it (logged)."""
    from qa_agent.console import quota

    if _owner(state):
        return True
    try:
        return quota.VisitorQuota().refusal_allowed(visitor_key(state, headers=headers))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Refusal limit unknown, allowing the run: %s", exc)
        return True


def record_refusal(*, state: MutableMapping | None = None,
                   headers: Mapping[str, Any] | None = None) -> None:
    """Count one refused question for this visitor (never the model quota)."""
    from qa_agent.console import quota

    try:
        quota.VisitorQuota().record(visitor_key(state, headers=headers), tier=quota.REFUSAL_TIER)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record a refused question: %s", exc)


def record_new_question(*, cached: bool = False, state: MutableMapping | None = None,
                        headers: Mapping[str, Any] | None = None) -> None:
    """Count one new run for this session's visitor (a cached answer never counts).

    Call it when a new, non-cached run starts. A broken quota file is logged,
    never raised: it must not stop an answer.
    """
    if cached:
        return
    from qa_agent.console import quota

    try:
        quota.VisitorQuota().record(visitor_key(state, headers=headers), tier=_quota_tier(state))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record a new question in the visitor quota: %s", exc)
