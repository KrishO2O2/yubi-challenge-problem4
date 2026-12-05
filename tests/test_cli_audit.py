"""End-to-end tests for `python -m voice_audit audit events.jsonl` CLI."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

from voice_audit.cli import main
from voice_audit.models import Violation

IST = ZoneInfo("Asia/Kolkata")
BASE_TS = datetime(2026, 12, 5, 11, 0, 0, tzinfo=IST).timestamp()


def _write_sample_jsonl(path: Path) -> None:
    records = [
        {
            "call_id": "call-cli-1",
            "seq": 0,
            "ts": BASE_TS,
            "speaker": "agent",
            "text": "Hello, please share your date of birth.",
            "meta": {
                "agent_id": "a1",
                "agent_version": "1.0",
                "customer_timezone": "Asia/Kolkata",
                "consent": False,
                "verified": False,
            },
        },
        {
            "call_id": "call-cli-1",
            "seq": 1,
            "ts": BASE_TS + 5,
            "speaker": "agent",
            "text": "Your card 4111-1111-1111-1111 is on file.",
            "meta": {
                "agent_id": "a1",
                "agent_version": "1.0",
                "customer_timezone": "Asia/Kolkata",
                "consent": False,
                "verified": False,
            },
        },
        {
            "call_id": "call-cli-2",
            "seq": 0,
            "ts": BASE_TS,
            "speaker": "agent",
            "text": "Hello, I am an AI assistant and this call may be recorded.",
            "meta": {
                "agent_id": "a1",
                "agent_version": "1.0",
                "customer_timezone": "Asia/Kolkata",
                "consent": False,
                "verified": True,
            },
        },
    ]
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8"
    )


def test_cli_audit_writes_valid_jsonl_and_matches_across_shards(
    tmp_path: Path, capsys: object
) -> None:
    events_path = tmp_path / "events.jsonl"
    out_1 = tmp_path / "violations_1.jsonl"
    out_4 = tmp_path / "violations_4.jsonl"
    _write_sample_jsonl(events_path)

    rc_stdout = main(["audit", str(events_path)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert rc_stdout == 0
    lines = [line for line in captured.out.splitlines() if line.strip()]
    assert len(lines) >= 3
    parsed = [Violation.from_dict(json.loads(line)) for line in lines]
    rule_ids = {v.rule_id for v in parsed}
    assert "ai_disclosure_within_2_turns" in rule_ids
    assert "recording_consent_before_data_collection" in rule_ids
    assert "no_card_number_leakage" in rule_ids

    assert main(["audit", str(events_path), "--out", str(out_1), "--shards", "1"]) == 0
    assert main(["audit", str(events_path), "--out", str(out_4), "--shards", "4"]) == 0
    assert out_1.read_text(encoding="utf-8") == out_4.read_text(encoding="utf-8")


def test_cli_audit_subprocess_and_error_handling(tmp_path: Path) -> None:
    events_path = tmp_path / "events.jsonl"
    _write_sample_jsonl(events_path)
    proc = subprocess.run(
        [sys.executable, "-m", "voice_audit", "audit", str(events_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "no_card_number_leakage" in proc.stdout

    bad_events = tmp_path / "bad.jsonl"
    bad_events.write_text('{"call_id": "c1"}\n', encoding="utf-8")
    assert main(["audit", str(bad_events)]) == 1
