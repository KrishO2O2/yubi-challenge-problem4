"""Tests for the CLI policy summary entrypoint."""

from __future__ import annotations

from pathlib import Path

from voice_audit.cli import main


def test_cli_prints_loaded_policy_summary(capsys: object) -> None:
    policy_path = Path(__file__).resolve().parents[1] / "policies" / "default_policy.yaml"
    exit_code = main(["--policy", str(policy_path)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert exit_code == 0
    assert "yubi-voice-agent-baseline" in captured.out
    assert "10 total, 10 enabled" in captured.out
    assert "ai_disclosure_within_2_turns" in captured.out
    assert "no_card_number_leakage" in captured.out


def test_cli_fails_closed_on_invalid_policy(tmp_path: Path, capsys: object) -> None:
    bad_file = tmp_path / "bad.yaml"
    bad_file.write_text("version: '1.0'\npolicy_id: 'bad'\nrules: []\n", encoding="utf-8")
    exit_code = main(["--policy", str(bad_file)])
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    assert exit_code == 1
    assert "Policy validation failed" in captured.err
