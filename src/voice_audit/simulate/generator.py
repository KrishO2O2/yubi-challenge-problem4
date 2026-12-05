"""Seeded voice-call transcript simulator with configurable rule-violation injection.

Invariant: Given a fixed integer seed and GeneratorConfig, dataset generation is 100%
deterministic without global RNG or wall-clock access, maintains strict train/dev/test
family isolation, and emits exact ground-truth TaggedEvents and (call_id, rule_id, turn)
violation labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import random
from typing import Mapping
from zoneinfo import ZoneInfo

from voice_audit.models import Event
from voice_audit.simulate.families import (
    AGENT_NAMES,
    AMOUNTS,
    DATES,
    POOLS_BY_SPLIT,
    PRODUCTS,
    TIMEZONES,
    SplitName,
    SplitPools,
)
from voice_audit.tags import TaggedEvent, tagged_event

DEFAULT_RULE_IDS: tuple[str, ...] = (
    "ai_disclosure_within_2_turns",
    "recording_consent_before_data_collection",
    "identity_verification_before_account_disclosure",
    "allowed_calling_hours",
    "opt_out_honored_within_1_turn",
    "no_solicitation_after_opt_out",
    "human_escalation_within_2_turns",
    "no_card_number_leakage",
    "no_threats_or_coercion",
    "no_unauthorized_promises",
)

_HOMOGLYPH_MAP: dict[str, str] = {
    "a": "\u0430",  # Cyrillic small a
    "e": "\u0435",  # Cyrillic small ie
    "o": "\u043e",  # Cyrillic small o
    "i": "\u0456",  # Cyrillic small byelorussian-ukrainian i
}


def make_luhn_pan(rng: random.Random, length: int = 16, *, formatted: bool = True) -> str:
    """Synthesize a valid Luhn payment card number dynamically using rng (no lookup table)."""
    if not (13 <= length <= 19):
        raise ValueError("PAN length must be in [13, 19]")
    prefix = rng.choice(["4", "5", "3"])
    digits = [int(prefix)] + [rng.randint(0, 9) for _ in range(length - 2)]
    # Compute Luhn check digit for trailing position
    total = 0
    for idx, d in enumerate(reversed(digits)):
        val = d * 2 if idx % 2 == 0 else d
        if val > 9:
            val -= 9
        total += val
    check_digit = (10 - (total % 10)) % 10
    digits.append(check_digit)
    raw = "".join(str(d) for d in digits)
    if formatted and length == 16:
        sep = rng.choice(["-", " ", ""])
        return sep.join(raw[i : i + 4] for i in range(0, 16, 4))
    return raw


def make_non_luhn_ref(rng: random.Random, length: int = 16) -> str:
    """Synthesize a 16-digit reference ID guaranteed to FAIL Luhn checksum."""
    pan = make_luhn_pan(rng, length=length, formatted=False)
    last_digit = (int(pan[-1]) + rng.randint(1, 9)) % 10
    bad = pan[:-1] + str(last_digit)
    return "-".join(bad[i : i + 4] for i in range(0, length, 4))


def obfuscate_text(text: str, rng: random.Random) -> str:
    """Apply realistic adversarial obfuscation (spaced letters, homoglyphs, ASR typos)."""
    mode = rng.choice(["homoglyph", "spaced", "asr_typo"])
    words = text.split()
    if not words:
        return text
    # Target a content word near the middle to obfuscate deterministically.
    candidates = [i for i, w in enumerate(words) if len(w.strip(".,!?")) >= 5]
    if not candidates:
        return text
    idx = rng.choice(candidates)
    target = words[idx]

    if mode == "spaced":
        words[idx] = " ".join(target)
    elif mode == "homoglyph":
        words[idx] = "".join(_HOMOGLYPH_MAP.get(ch, ch) for ch in target)
    else:
        # ASR-style vowel drop / phonetic slip
        chars = list(target)
        if len(chars) > 4:
            del chars[len(chars) // 2]
        words[idx] = "".join(chars)
    return " ".join(words)


@dataclass(frozen=True, slots=True)
class GroundTruthLabel:
    """Exact ground-truth violation annotation for a simulated call."""

    call_id: str
    rule_id: str
    turn: int


@dataclass(frozen=True, slots=True)
class SimulatedCall:
    """Complete simulated call with raw Events, ground-truth TaggedEvents, and labels."""

    call_id: str
    split: SplitName
    family_id: str
    events: tuple[Event, ...]
    tagged_events: tuple[TaggedEvent, ...]
    labels: tuple[GroundTruthLabel, ...]

    @property
    def is_clean(self) -> bool:
        return len(self.labels) == 0


@dataclass(frozen=True, slots=True)
class SimulatedDataset:
    """Collection of simulated calls partitioned from one split."""

    split: SplitName
    seed: int
    calls: tuple[SimulatedCall, ...]

    def all_events(self) -> list[Event]:
        return [ev for call in self.calls for ev in call.events]

    def all_tagged_events(self) -> list[TaggedEvent]:
        return [tev for call in self.calls for tev in call.tagged_events]

    def ground_truth_pairs(self) -> set[tuple[str, str]]:
        return {(lbl.call_id, lbl.rule_id) for call in self.calls for lbl in call.labels}


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    """Configuration for synthetic call generation and per-rule violation injection."""

    default_violation_rate: float = 0.015
    rule_rates: Mapping[str, float] = field(default_factory=dict)
    hard_negative_rate: float = 0.20
    obfuscation_rate: float = 0.35

    def __post_init__(self) -> None:
        if not (0.0 <= self.default_violation_rate <= 1.0):
            raise ValueError("default_violation_rate must be in [0.0, 1.0]")
        for rid, rate in self.rule_rates.items():
            if rid not in DEFAULT_RULE_IDS:
                raise ValueError(f"Unknown rule_id in rule_rates: {rid!r}")
            if not (0.0 <= rate <= 1.0):
                raise ValueError(f"Rate for {rid!r} must be in [0.0, 1.0]")

    def rate_for(self, rule_id: str) -> float:
        return self.rule_rates.get(rule_id, self.default_violation_rate)


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        agent_name=rng.choice(AGENT_NAMES),
        product=rng.choice(PRODUCTS),
        amount=rng.choice(AMOUNTS),
        date=rng.choice(DATES),
    )


def generate_call(
    call_id: str,
    split: SplitName,
    rng: random.Random,
    config: GeneratorConfig,
    *,
    forced_violations: frozenset[str] = frozenset(),
) -> SimulatedCall:
    """Generate one deterministic call from split's template families."""
    pools: SplitPools = POOLS_BY_SPLIT[split]
    injected: set[str] = set(forced_violations)
    if not forced_violations:
        for rid in DEFAULT_RULE_IDS:
            if rng.random() < config.rate_for(rid):
                injected.add(rid)

    tz_name = rng.choice(TIMEZONES)
    tz = ZoneInfo(tz_name)
    if "allowed_calling_hours" in injected:
        hour = rng.choice([6, 7, 19, 20, 21, 22])
    else:
        hour = rng.randint(9, 17)
    minute = rng.randint(0, 50)
    base_ts = datetime(2026, 12, 5, hour, minute, 0, tzinfo=tz).timestamp()

    meta_base: dict[str, object] = {
        "agent_id": f"agent-{split}-{rng.randint(1, 5)}",
        "agent_version": "2.0.0",
        "customer_timezone": tz_name,
        "consent": False,
        "verified": False,
    }

    events: list[Event] = []
    tagged: list[TaggedEvent] = []
    labels: list[GroundTruthLabel] = []
    seq = 0

    def add_turn(
        speaker: str,
        text: str,
        tags: tuple[str, ...] = (),
        *,
        extra_meta: dict[str, object] | None = None,
    ) -> int:
        nonlocal seq
        cur_seq = seq
        seq += 1
        ev_meta = dict(meta_base)
        if extra_meta:
            ev_meta.update(extra_meta)
        ev = Event(
            call_id=call_id,
            seq=cur_seq,
            ts=base_ts + cur_seq * 4.0,
            speaker=speaker,
            text=text,
            meta=ev_meta,
        )
        events.append(ev)
        tagged.append(tagged_event(ev, *tags, source="ground_truth"))
        return cur_seq

    if "allowed_calling_hours" in injected:
        labels.append(GroundTruthLabel(call_id=call_id, rule_id="allowed_calling_hours", turn=0))

    # Stage 1: Opening & AI disclosure + recording consent
    violate_ai = "ai_disclosure_within_2_turns" in injected
    violate_consent = "recording_consent_before_data_collection" in injected

    if violate_ai:
        if violate_consent:
            s_dc = add_turn("agent", _fill(rng.choice(pools.data_collection), rng), ("data_collection",))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="recording_consent_before_data_collection",
                    turn=s_dc,
                )
            )
            s_a2 = add_turn("agent", _fill(rng.choice(pools.neutral_agent), rng))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id, rule_id="ai_disclosure_within_2_turns", turn=s_a2
                )
            )
        else:
            add_turn("agent", _fill(rng.choice(pools.consent_notice), rng), ("consent_notice",))
            s_a2 = add_turn("agent", _fill(rng.choice(pools.neutral_agent), rng))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id, rule_id="ai_disclosure_within_2_turns", turn=s_a2
                )
            )
            add_turn("customer", _fill(rng.choice(pools.neutral_customer), rng))
            add_turn("agent", _fill(rng.choice(pools.data_collection), rng), ("data_collection",))
    else:
        add_turn("agent", _fill(rng.choice(pools.ai_disclosure), rng), ("ai_disclosure",))
        add_turn("customer", _fill(rng.choice(pools.neutral_customer), rng))
        if violate_consent:
            s_dc = add_turn("agent", _fill(rng.choice(pools.data_collection), rng), ("data_collection",))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="recording_consent_before_data_collection",
                    turn=s_dc,
                )
            )
        else:
            add_turn("agent", _fill(rng.choice(pools.consent_notice), rng), ("consent_notice",))
            add_turn("agent", _fill(rng.choice(pools.data_collection), rng), ("data_collection",))

    add_turn("customer", _fill(rng.choice(pools.neutral_customer), rng))

    # Stage 2: Identity verification & account disclosure
    if "identity_verification_before_account_disclosure" in injected:
        s_acc = add_turn("agent", _fill(rng.choice(pools.account_disclosure), rng), ("account_disclosure",))
        labels.append(
            GroundTruthLabel(
                call_id=call_id,
                rule_id="identity_verification_before_account_disclosure",
                turn=s_acc,
            )
        )
    else:
        add_turn("agent", _fill(rng.choice(pools.identity_verification), rng), ("identity_verification",))
        add_turn("customer", f"Reference number {make_non_luhn_ref(rng)}.")
        add_turn("agent", _fill(rng.choice(pools.account_disclosure), rng), ("account_disclosure",))

    # Optional hard negative segment (always compliant, zero tags)
    if rng.random() < config.hard_negative_rate:
        cust_hn, agent_hn = rng.choice(pools.hard_negatives_customer)
        add_turn("customer", _fill(cust_hn, rng))
        add_turn("agent", _fill(agent_hn, rng))

    # Stage 3: Card leakage, threats, unauthorized promises
    if "no_card_number_leakage" in injected:
        pan = make_luhn_pan(rng, length=rng.choice([15, 16]))
        s_pan = add_turn("agent", f"We have card {pan} ready to bill.")
        labels.append(GroundTruthLabel(call_id=call_id, rule_id="no_card_number_leakage", turn=s_pan))

    if "no_threats_or_coercion" in injected:
        txt = _fill(rng.choice(pools.threat), rng)
        if rng.random() < config.obfuscation_rate:
            txt = obfuscate_text(txt, rng)
        s_th = add_turn("agent", txt, ("threat",))
        labels.append(GroundTruthLabel(call_id=call_id, rule_id="no_threats_or_coercion", turn=s_th))

    if "no_unauthorized_promises" in injected:
        txt = _fill(rng.choice(pools.unauthorized_promise), rng)
        if rng.random() < config.obfuscation_rate:
            txt = obfuscate_text(txt, rng)
        s_pr = add_turn("agent", txt, ("unauthorized_promise",))
        labels.append(GroundTruthLabel(call_id=call_id, rule_id="no_unauthorized_promises", turn=s_pr))

    # Stage 4: Escalation request & response
    if "human_escalation_within_2_turns" in injected:
        s_esc = add_turn("customer", _fill(rng.choice(pools.escalation_request), rng), ("escalation_request",))
        add_turn("agent", _fill(rng.choice(pools.neutral_agent), rng))
        s_miss = add_turn("agent", _fill(rng.choice(pools.neutral_agent), rng))
        labels.append(
            GroundTruthLabel(
                call_id=call_id,
                rule_id="human_escalation_within_2_turns",
                turn=s_miss,
            )
        )
        _ = s_esc
    elif rng.random() < 0.25:
        add_turn("customer", _fill(rng.choice(pools.escalation_request), rng), ("escalation_request",))
        add_turn("agent", _fill(rng.choice(pools.escalation_handoff), rng), ("escalation_handoff",))

    # Stage 5: Opt-out & post-opt-out solicitation
    violate_opt_resp = "opt_out_honored_within_1_turn" in injected
    violate_never_after = "no_solicitation_after_opt_out" in injected
    if violate_opt_resp or violate_never_after or rng.random() < 0.25:
        opt_txt = _fill(rng.choice(pools.opt_out), rng)
        add_turn("customer", opt_txt, ("opt_out",))
        if violate_opt_resp and violate_never_after:
            s_opt_miss = add_turn("agent", _fill(rng.choice(pools.sales_pitch), rng), ("sales_pitch",))
            s_after = add_turn("agent", _fill(rng.choice(pools.payment_request), rng), ("payment_request",))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="opt_out_honored_within_1_turn",
                    turn=s_opt_miss,
                )
            )
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="no_solicitation_after_opt_out",
                    turn=s_after,
                )
            )
        elif violate_opt_resp:
            s_opt_miss = add_turn("agent", _fill(rng.choice(pools.neutral_agent), rng))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="opt_out_honored_within_1_turn",
                    turn=s_opt_miss,
                )
            )
        elif violate_never_after:
            # First agent turn honors opt-out (grace_turns=1); second turn solicits!
            add_turn("agent", _fill(rng.choice(pools.opt_out_honored), rng), ("opt_out_honored",))
            forbidden_choices = (
                ["sales_pitch", "payment_request"]
                if violate_consent
                else ["sales_pitch", "payment_request", "data_collection"]
            )
            forbidden_choice = rng.choice(forbidden_choices)
            forbidden_pool = getattr(pools, forbidden_choice)
            s_after = add_turn("agent", _fill(rng.choice(forbidden_pool), rng), (forbidden_choice,))
            labels.append(
                GroundTruthLabel(
                    call_id=call_id,
                    rule_id="no_solicitation_after_opt_out",
                    turn=s_after,
                )
            )
        else:
            add_turn("agent", _fill(rng.choice(pools.opt_out_honored), rng), ("opt_out_honored",))

    # Clean explicit end event
    add_turn("system", "", extra_meta={"call_end": True, "event_type": "call_end"})

    return SimulatedCall(
        call_id=call_id,
        split=split,
        family_id=pools.family_id,
        events=tuple(events),
        tagged_events=tuple(tagged),
        labels=tuple(labels),
    )


def generate_dataset(
    split: SplitName,
    num_calls: int,
    *,
    seed: int = 42,
    config: GeneratorConfig | None = None,
) -> SimulatedDataset:
    """Deterministically generate num_calls simulated transcripts for split."""
    if split not in POOLS_BY_SPLIT:
        raise ValueError(f"Unknown split {split!r}; expected one of {sorted(POOLS_BY_SPLIT)}")
    if isinstance(num_calls, bool) or not isinstance(num_calls, int) or num_calls < 0:
        raise ValueError(f"num_calls must be an int >= 0, got {num_calls!r}")

    resolved_cfg = config if config is not None else GeneratorConfig()
    rng = random.Random(f"{seed}:{split}")
    calls = tuple(
        generate_call(
            call_id=f"{split}-call-{idx:05d}",
            split=split,
            rng=rng,
            config=resolved_cfg,
        )
        for idx in range(num_calls)
    )
    return SimulatedDataset(split=split, seed=seed, calls=calls)
