from __future__ import annotations

import json
from pathlib import Path

import pytest

from tradingcodex_service.application.analysis_runs import begin_analysis_run
from tradingcodex_service.application.analysis_usage import (
    aggregate_run_usage,
    bind_turn_usage_context,
    list_analysis_usage,
    record_turn_usage,
)
from tradingcodex_service.application.runtime import ensure_workspace_manifest


def test_turn_usage_aggregates_retries_aborts_and_roles_without_duplicate_replays(tmp_path: Path) -> None:
    ensure_workspace_manifest(tmp_path)
    run_id = "analysis-token-usage"
    begin_analysis_run(tmp_path, "Analyze exact usage.", run_id=run_id, apply_investor_context=False)
    scope = {"session_id": "session-a", "turn_id": "turn-a"}
    assert bind_turn_usage_context(tmp_path, {
        **scope,
        "tool_input": {"workflow_run_id": run_id, "principal_id": "fundamental-analyst"},
    })["status"] == "recorded"

    aborted = {
        **scope,
        "attempt_id": "attempt-1",
        "status": "aborted",
        "usage": {
            "input_tokens": 100,
            "cached_input_tokens": 40,
            "output_tokens": 20,
            "reasoning_tokens": 8,
            "total_tokens": 128,
        },
    }
    assert record_turn_usage(tmp_path, aborted)["status"] == "recorded"
    assert record_turn_usage(tmp_path, aborted)["status"] == "existing"
    assert record_turn_usage(tmp_path, {
        **scope,
        "attempt_id": "attempt-2",
        "status": "completed",
        "usage": {
            "input_tokens": 110,
            "cached_input_tokens": 50,
            "output_tokens": 25,
            "reasoning_tokens": 10,
            "total_tokens": 145,
        },
    })["status"] == "recorded"

    usage = aggregate_run_usage(tmp_path, run_id)
    assert usage["turn_attempt_count"] == 2
    assert usage["terminal_status_counts"] == {"aborted": 1, "completed": 1}
    assert usage["totals"]["input_tokens"]["value"] == 210
    assert usage["totals"]["cached_input_tokens"]["value"] == 90
    assert usage["totals"]["output_tokens"]["value"] == 45
    assert usage["totals"]["reasoning_tokens"]["value"] == 18
    assert usage["totals"]["total_tokens"]["value"] == 273
    assert usage["by_role"]["fundamental-analyst"]["turn_attempt_count"] == 2
    ledger = (tmp_path / ".tradingcodex/mainagent/runs" / run_id / "turn-usage.json").read_text(encoding="utf-8")
    for raw_identifier in ("session-a", "turn-a", "attempt-1", "attempt-2"):
        assert raw_identifier not in ledger


def test_turn_usage_marks_missing_fields_unavailable_instead_of_estimating(tmp_path: Path) -> None:
    ensure_workspace_manifest(tmp_path)
    run_id = "analysis-partial-token-usage"
    begin_analysis_run(tmp_path, "Analyze partial usage.", run_id=run_id, apply_investor_context=False)
    record_turn_usage(tmp_path, {
        "workflow_run_id": run_id,
        "turn_id": "turn-partial",
        "role": "head-manager",
        "status": "aborted",
        "usage": {
            "input_tokens": 7,
            "output_tokens": 3,
            "input_tokens_details": {"cached_tokens": 2},
        },
    })

    totals = aggregate_run_usage(tmp_path, run_id)["totals"]
    assert totals["input_tokens"]["value"] == 7
    assert totals["output_tokens"]["value"] == 3
    assert totals["cached_input_tokens"]["value"] == 2
    for field in ("reasoning_tokens", "total_tokens"):
        assert totals[field] == {
            "value": None,
            "availability": "unavailable",
            "available_attempt_count": 0,
            "unavailable_attempt_count": 1,
        }


def test_turn_usage_rejects_conflicting_replay(tmp_path: Path) -> None:
    ensure_workspace_manifest(tmp_path)
    run_id = "analysis-conflicting-token-usage"
    begin_analysis_run(tmp_path, "Analyze replay integrity.", run_id=run_id, apply_investor_context=False)
    payload = {
        "workflow_run_id": run_id,
        "turn_id": "turn-one",
        "attempt_id": "attempt-one",
        "usage": {"total_tokens": 10},
    }
    record_turn_usage(tmp_path, payload)
    with pytest.raises(ValueError, match="changed after it was recorded"):
        record_turn_usage(tmp_path, {**payload, "usage": {"total_tokens": 11}})


def test_turn_usage_detects_tampering_and_bounds_viewer_projection(tmp_path: Path) -> None:
    ensure_workspace_manifest(tmp_path)
    for index in range(2):
        run_id = f"analysis-viewer-usage-{index}"
        begin_analysis_run(tmp_path, f"Analyze usage {index}.", run_id=run_id, apply_investor_context=False)
        record_turn_usage(tmp_path, {
            "workflow_run_id": run_id,
            "turn_id": f"turn-{index}",
            "usage": {"total_tokens": index + 1},
        })
    assert len(list_analysis_usage(tmp_path, limit=1)) == 1

    path = tmp_path / ".tradingcodex/mainagent/runs/analysis-viewer-usage-0/turn-usage.json"
    path.write_text(path.read_text(encoding="utf-8").replace('"total_tokens": 1', '"total_tokens": 9'), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity check failed"):
        aggregate_run_usage(tmp_path, "analysis-viewer-usage-0")


def test_turn_usage_reads_only_exact_current_turn_usage_from_codex_transcript(tmp_path: Path) -> None:
    ensure_workspace_manifest(tmp_path)
    run_id = "analysis-transcript-usage"
    turn_id = "turn-current"
    begin_analysis_run(tmp_path, "Analyze transcript usage.", run_id=run_id, apply_investor_context=False)
    transcript = tmp_path / "rollout.jsonl"
    events = [
        {"type": "session_meta", "payload": {"agent_role": "macro-analyst", "base_instructions": "must-not-persist"}},
        {"type": "turn_context", "payload": {"turn_id": "turn-previous", "summary": "must-not-be-read"}},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": {"total_tokens": 99}}}},
        {"type": "event_msg", "payload": {"type": "task_started", "turn_id": turn_id}},
        {"timestamp": "one", "type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 10,
            "cached_input_tokens": 4,
            "output_tokens": 3,
            "reasoning_output_tokens": 2,
            "total_tokens": 13,
        }}}},
        {"type": "response_item", "payload": {"type": "reasoning", "content": "private-reasoning-must-not-persist"}},
        {"timestamp": "two", "type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 12,
            "cached_input_tokens": 5,
            "output_tokens": 4,
            "reasoning_output_tokens": 1,
            "total_tokens": 16,
        }}}},
    ]
    transcript.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    bind_turn_usage_context(tmp_path, {
        "session_id": "child-pre-tool-session",
        "turn_id": "child-pre-tool-turn",
        "transcript_path": str(transcript),
        "tool_input": {"workflow_run_id": run_id},
    })
    record_turn_usage(tmp_path, {
        "session_id": "child-stop-session",
        "transcript_path": str(transcript),
    })

    usage = aggregate_run_usage(tmp_path, run_id)
    assert usage["turn_attempt_count"] == 2
    assert usage["totals"]["input_tokens"]["value"] == 22
    assert usage["totals"]["reasoning_tokens"]["value"] == 3
    assert usage["by_role"]["macro-analyst"]["turn_attempt_count"] == 2
    ledger = (tmp_path / ".tradingcodex/mainagent/runs" / run_id / "turn-usage.json").read_text(encoding="utf-8")
    assert "private-reasoning-must-not-persist" not in ledger
    assert "must-not-be-read" not in ledger
    assert "must-not-persist" not in ledger
