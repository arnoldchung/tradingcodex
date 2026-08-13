from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from tradingcodex_service.application.analysis_runs import ANALYSIS_RUNS_ROOT, read_analysis_run
from tradingcodex_service.application.common import (
    exclusive_file_lock,
    now_iso,
    read_json,
    safe_workspace_path,
    stable_hash,
    write_json,
)


TURN_USAGE_FILE = "turn-usage.json"
TURN_BINDINGS_FILE = "turn-bindings.json"
TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
)
MAX_TRANSCRIPT_BYTES = 128 * 1024 * 1024
MAX_TRANSCRIPT_LINES = 1_000_000


def record_turn_usage(workspace_root: Path | str, payload: dict[str, Any]) -> dict[str, Any]:
    """Record one exact native turn attempt from a terminal lifecycle payload."""

    root = Path(workspace_root).expanduser().resolve()
    binding = _find_turn_binding(root, payload)
    run_id = _text(payload, "workflow_run_id", "workflowRunId") or str(binding.get("workflow_run_id") or "")
    if not run_id or not read_analysis_run(root, run_id):
        return {"status": "ignored", "reason": "workflow_run_unavailable"}
    turn_id = _text(payload, "turn_id", "turnId") or _transcript_last_turn_id(payload)
    role = (
        _text(payload, "role", "role_id", "agent_role", "agent_type")
        or str(binding.get("role") or "")
        or _transcript_role(payload)
        or "unavailable"
    )
    if not turn_id:
        return {"status": "ignored", "reason": "turn_id_unavailable"}

    attempts = _usage_attempts(payload, turn_id)
    path = _usage_path(root, run_id)
    with exclusive_file_lock(path):
        document = _read_ledger(path, "analysis turn usage")
        records = document.get("turn_attempts", [])
        if not isinstance(records, list):
            raise ValueError("analysis turn usage attempts are not an array")
        added: list[dict[str, Any]] = []
        for attempt_id, usage in attempts:
            record = _attempt_record(payload, turn_id, attempt_id, role, usage)
            existing = next(
                (item for item in records if isinstance(item, dict) and item.get("attempt_key") == record["attempt_key"]),
                None,
            )
            if existing:
                comparable = {key: value for key, value in record.items() if key != "recorded_at"}
                prior = {key: value for key, value in existing.items() if key != "recorded_at"}
                if comparable != prior:
                    raise ValueError("analysis turn usage attempt changed after it was recorded")
                continue
            records.append(record)
            added.append(record)
        if not added:
            return {"status": "existing", "records": []}
        updated = {
            "schema_version": 1,
            "marker": "tradingcodex-analysis-turn-usage",
            "workflow_run_id": run_id,
            "turn_attempts": records,
        }
        updated["record_hash"] = _record_hash(updated)
        write_json(path, updated)
    return {"status": "recorded", "records": added}


def bind_turn_usage_context(workspace_root: Path | str, payload: dict[str, Any]) -> dict[str, Any]:
    """Bind an opaque native turn scope to a run when a run-bound tool is observed."""

    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return {"status": "ignored", "reason": "tool_input_unavailable"}
    run_id = _text(tool_input, "workflow_run_id", "workflowRunId")
    turn_scope = _turn_scope_hash(payload)
    transcript_hash = _transcript_path_hash(payload)
    root = Path(workspace_root).expanduser().resolve()
    if not run_id or not turn_scope or not read_analysis_run(root, run_id):
        return {"status": "ignored", "reason": "run_or_turn_unavailable"}
    role = (
        _text(payload, "role", "role_id", "agent_role", "agent_type")
        or _text(tool_input, "role", "producer_role", "principal_id")
        or _transcript_role(payload)
        or "unavailable"
    )
    path = _binding_path(root, run_id)
    binding = {
        "turn_scope_sha256": turn_scope,
        "transcript_path_sha256": transcript_hash or None,
        "workflow_run_id": run_id,
        "role": role,
    }
    with exclusive_file_lock(path):
        document = _read_ledger(path, "analysis turn bindings")
        bindings = document.get("bindings", []) if isinstance(document, dict) else []
        if not isinstance(bindings, list):
            raise ValueError("analysis turn bindings are not an array")
        existing = next((item for item in bindings if isinstance(item, dict) and item.get("turn_scope_sha256") == turn_scope), None)
        if existing:
            if existing != binding:
                raise ValueError("native turn is already bound to different analysis usage context")
            return {"status": "existing", "binding": existing}
        bindings.append(binding)
        updated = {
            "schema_version": 1,
            "marker": "tradingcodex-analysis-turn-bindings",
            "workflow_run_id": run_id,
            "bindings": bindings,
        }
        updated["record_hash"] = _record_hash(updated)
        write_json(path, updated)
    return {"status": "recorded", "binding": binding}


def aggregate_run_usage(workspace_root: Path | str, workflow_run_id: str) -> dict[str, Any]:
    root = Path(workspace_root).expanduser().resolve()
    path = _usage_path(root, workflow_run_id)
    document = _read_ledger(path, "analysis turn usage")
    records = document.get("turn_attempts", []) if isinstance(document, dict) else []
    attempts = [item for item in records if isinstance(item, dict)] if isinstance(records, list) else []
    roles: dict[str, list[dict[str, Any]]] = {}
    for attempt in attempts:
        roles.setdefault(str(attempt.get("role") or "unavailable"), []).append(attempt)
    return {
        "schema_version": 1,
        "workflow_run_id": workflow_run_id,
        "turn_attempt_count": len(attempts),
        "terminal_status_counts": _status_counts(attempts),
        "by_role": {role: _aggregate_attempts(items) for role, items in sorted(roles.items())},
        "totals": _aggregate_attempts(attempts),
    }


def list_analysis_usage(workspace_root: Path | str, *, limit: int = 100) -> list[dict[str, Any]]:
    root = Path(workspace_root).expanduser().resolve()
    base = safe_workspace_path(root, ANALYSIS_RUNS_ROOT, allowed_roots=(ANALYSIS_RUNS_ROOT,))
    if not base.is_dir():
        return []
    candidates = [path for path in base.iterdir() if path.is_dir() and (path / TURN_USAGE_FILE).is_file()]
    candidates.sort(key=lambda path: (path / TURN_USAGE_FILE).stat().st_mtime_ns, reverse=True)
    return [aggregate_run_usage(root, path.name) for path in candidates[:max(0, min(limit, 500))]]


def _aggregate_attempts(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"turn_attempt_count": len(attempts)}
    for field in TOKEN_FIELDS:
        values = [item.get("tokens", {}).get(field) for item in attempts]
        available = [value for value in values if isinstance(value, int) and not isinstance(value, bool)]
        result[field] = {
            "value": sum(available) if len(available) == len(values) and values else None,
            "availability": "available" if len(available) == len(values) and values else "unavailable",
            "available_attempt_count": len(available),
            "unavailable_attempt_count": len(values) - len(available),
        }
    return result


def _usage_path(root: Path, run_id: str) -> Path:
    return safe_workspace_path(root, ANALYSIS_RUNS_ROOT / run_id / TURN_USAGE_FILE, allowed_roots=(ANALYSIS_RUNS_ROOT,))


def _binding_path(root: Path, run_id: str) -> Path:
    return safe_workspace_path(root, ANALYSIS_RUNS_ROOT / run_id / TURN_BINDINGS_FILE, allowed_roots=(ANALYSIS_RUNS_ROOT,))


def _find_turn_binding(root: Path, payload: dict[str, Any]) -> dict[str, Any]:
    turn_scope = _turn_scope_hash(payload)
    transcript_hash = _transcript_path_hash(payload)
    base = safe_workspace_path(root, ANALYSIS_RUNS_ROOT, allowed_roots=(ANALYSIS_RUNS_ROOT,))
    if (not turn_scope and not transcript_hash) or not base.is_dir():
        return {}
    for run_dir in base.iterdir():
        path = run_dir / TURN_BINDINGS_FILE
        if not run_dir.is_dir() or not path.is_file():
            continue
        document = _read_ledger(path, "analysis turn bindings")
        bindings = document.get("bindings", []) if isinstance(document, dict) else []
        for binding in bindings if isinstance(bindings, list) else []:
            if not isinstance(binding, dict):
                continue
            if turn_scope and binding.get("turn_scope_sha256") == turn_scope:
                return binding
            if transcript_hash and binding.get("transcript_path_sha256") == transcript_hash:
                return binding
    return {}


def _turn_scope_hash(payload: dict[str, Any]) -> str:
    session_id = _text(payload, "session_id", "sessionId")
    turn_id = _text(payload, "turn_id", "turnId")
    if not session_id or not turn_id:
        return ""
    return hashlib.sha256(f"{session_id}\0{turn_id}".encode("utf-8")).hexdigest()


def _transcript_path_hash(payload: dict[str, Any]) -> str:
    value = _text(payload, "transcript_path", "transcriptPath")
    return hashlib.sha256(value.encode("utf-8")).hexdigest() if value else ""


def _usage_object(payload: dict[str, Any]) -> dict[str, Any]:
    for key in ("usage", "token_usage", "tokenUsage"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value
    return payload


def _usage_attempts(payload: dict[str, Any], turn_id: str) -> list[tuple[str, dict[str, Any]]]:
    direct = _usage_object(payload)
    if any(_token_value(direct, field) is not None for field in TOKEN_FIELDS):
        return [(_attempt_identity(payload), direct)]
    transcript_attempts = _transcript_usage_attempts(payload, turn_id)
    return transcript_attempts or [("", {})]


def _transcript_usage_attempts(payload: dict[str, Any], turn_id: str) -> list[tuple[str, dict[str, Any]]]:
    raw_path = _text(payload, "transcript_path", "transcriptPath")
    if not raw_path:
        return []
    path = Path(raw_path).expanduser()
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TRANSCRIPT_BYTES:
            return []
    except OSError:
        return []
    active = False
    attempts: list[tuple[str, dict[str, Any]]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line_number > MAX_TRANSCRIPT_LINES:
                    break
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                event_type = str(event.get("type") or "")
                event_payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                payload_type = str(event_payload.get("type") or "")
                event_turn_id = str(event_payload.get("turn_id") or "")
                if event_type == "turn_context" or (event_type == "event_msg" and payload_type == "task_started"):
                    active = event_turn_id == turn_id
                    continue
                if not active or event_type != "event_msg" or payload_type != "token_count":
                    continue
                info = event_payload.get("info") if isinstance(event_payload.get("info"), dict) else {}
                usage = info.get("last_token_usage") if isinstance(info.get("last_token_usage"), dict) else None
                if usage is None:
                    continue
                timestamp = str(event.get("timestamp") or "")
                attempt_id = f"transcript:{line_number}:{timestamp}"
                attempts.append((attempt_id, usage))
    except (OSError, UnicodeError):
        return []
    return attempts


def _transcript_last_turn_id(payload: dict[str, Any]) -> str:
    """Return the final native turn ID without persisting the raw identifier."""

    raw_path = _text(payload, "transcript_path", "transcriptPath")
    if not raw_path:
        return ""
    path = Path(raw_path).expanduser()
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TRANSCRIPT_BYTES:
            return ""
        last_turn_id = ""
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line_number > MAX_TRANSCRIPT_LINES:
                    break
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                event_type = str(event.get("type") or "")
                event_payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                payload_type = str(event_payload.get("type") or "")
                if event_type == "turn_context" or (event_type == "event_msg" and payload_type == "task_started"):
                    candidate = event_payload.get("turn_id")
                    if isinstance(candidate, str) and candidate.strip():
                        last_turn_id = candidate.strip()
        return last_turn_id
    except (OSError, UnicodeError):
        return ""


def _transcript_role(payload: dict[str, Any]) -> str:
    raw_path = _text(payload, "transcript_path", "transcriptPath")
    if not raw_path:
        return ""
    path = Path(raw_path).expanduser()
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_TRANSCRIPT_BYTES:
            return ""
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if line_number > 20:
                    break
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeError):
                    continue
                if not isinstance(event, dict) or event.get("type") != "session_meta":
                    continue
                metadata = event.get("payload") if isinstance(event.get("payload"), dict) else {}
                role = metadata.get("agent_role")
                if isinstance(role, str) and role.strip():
                    return role.strip()
                source = metadata.get("source")
                if not isinstance(source, dict) or "subagent" not in source:
                    return "head-manager"
                return ""
    except (OSError, UnicodeError):
        return ""
    return ""


def _attempt_record(
    payload: dict[str, Any],
    turn_id: str,
    attempt_id: str,
    role: str,
    usage: dict[str, Any],
) -> dict[str, Any]:
    attempt_key = hashlib.sha256(f"{turn_id}\0{attempt_id or 'attempt-unavailable'}".encode("utf-8")).hexdigest()
    return {
        "attempt_key": attempt_key,
        "turn_id_sha256": hashlib.sha256(turn_id.encode("utf-8")).hexdigest(),
        "attempt_id_sha256": hashlib.sha256(attempt_id.encode("utf-8")).hexdigest() if attempt_id else None,
        "attempt_id_availability": "available" if attempt_id else "unavailable",
        "role": role,
        "terminal_status": _terminal_status(payload),
        "recorded_at": now_iso(),
        "tokens": {field: _token_value(usage, field) for field in TOKEN_FIELDS},
    }


def _attempt_identity(payload: dict[str, Any]) -> str:
    value = _text(payload, "attempt_id", "attemptId", "model_attempt_id", "response_id")
    if value:
        return value
    for key in ("retry_count", "retryCount", "retry_index", "retryIndex", "attempt"):
        candidate = payload.get(key)
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate >= 0:
            return f"{key}:{candidate}"
    return ""


def _token_value(usage: dict[str, Any], field: str) -> int | None:
    aliases = {
        "input_tokens": ("input_tokens", "inputTokens"),
        "cached_input_tokens": ("cached_input_tokens", "cachedInputTokens"),
        "output_tokens": ("output_tokens", "outputTokens"),
        "reasoning_tokens": ("reasoning_tokens", "reasoningTokens", "reasoning_output_tokens"),
        "total_tokens": ("total_tokens", "totalTokens"),
    }[field]
    for key in aliases:
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    detail_field = {
        "cached_input_tokens": ("input_tokens_details", "cached_tokens"),
        "reasoning_tokens": ("output_tokens_details", "reasoning_tokens"),
    }.get(field)
    if detail_field:
        details = usage.get(detail_field[0])
        value = details.get(detail_field[1]) if isinstance(details, dict) else None
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def _text(payload: dict[str, Any], *keys: str) -> str:
    for container in (payload, payload.get("context"), payload.get("metadata")):
        if not isinstance(container, dict):
            continue
        for key in keys:
            value = container.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _terminal_status(payload: dict[str, Any]) -> str:
    value = _text(payload, "terminal_status", "status", "stop_reason", "termination_reason")
    return value or "unavailable"


def _status_counts(attempts: list[dict[str, Any]]) -> dict[str, int]:
    result: dict[str, int] = {}
    for attempt in attempts:
        status = str(attempt.get("terminal_status") or "unavailable")
        result[status] = result.get(status, 0) + 1
    return result


def _read_ledger(path: Path, label: str) -> dict[str, Any]:
    document = read_json(path, {})
    if not document:
        return {}
    if not isinstance(document, dict):
        raise ValueError(f"{label} ledger is not a JSON object")
    if document.get("record_hash") != _record_hash(document):
        raise ValueError(f"{label} ledger integrity check failed")
    return document


def _record_hash(document: dict[str, Any]) -> str:
    return stable_hash({key: value for key, value in document.items() if key != "record_hash"})
