"""Unit tests for pattern validators including Luhn verification."""

from __future__ import annotations

import pytest

from voice_audit.validators import get_validator, luhn_check


@pytest.mark.parametrize(
    "valid_pan",
    [
        "4111111111111111",
        "4111-1111-1111-1111",
        "4111 1111 1111 1111",
        "378282246310005",
        "5555555555554444",
    ],
)
def test_luhn_accepts_valid_cards(valid_pan: str) -> None:
    assert luhn_check(valid_pan) is True


@pytest.mark.parametrize(
    "invalid_pan",
    [
        "4111111111111112",
        "0000000000000000",
        "411111111111",  # too short (<13)
        "4" * 20,  # too long (>19)
        "4111-1111-1111-111a",
        "",
    ],
)
def test_luhn_rejects_invalid_cards(invalid_pan: str) -> None:
    assert luhn_check(invalid_pan) is False


def test_luhn_rejects_non_string() -> None:
    with pytest.raises(TypeError):
        luhn_check(4111111111111111)  # type: ignore[arg-type]


def test_get_validator_errors_on_unknown() -> None:
    assert get_validator("luhn") is luhn_check
    with pytest.raises(ValueError, match="Unknown pattern validator"):
        get_validator("nonexistent")
