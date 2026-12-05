"""Command-line entrypoint for inspecting declarative voice-agent audit policies.

Invariant: CLI execution is deterministic, offline, and fails closed with a non-zero
exit status when a policy fails schema validation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

from voice_audit.annotator import LexiconAnnotator, LexiconError, load_lexicon
from voice_audit.bench import run_benchmark, run_sample_profile
from voice_audit.classifier import ClassifierConfig, train_from_datasets
from voice_audit.engine import (
    EngineConfig,
    StreamInputError,
    audit_events,
    iter_events_jsonl,
)
from voice_audit.judge import StubJudge
from voice_audit.policy import (
    AllowedHoursParams,
    ForbiddenPatternParams,
    MustPrecedeParams,
    NeverAfterParams,
    Policy,
    PolicyError,
    RespondWithinKTurnsParams,
    Rule,
    SemanticParams,
    WithinFirstNTurnsParams,
    load_policy,
)
from voice_audit.router import RoutedAuditPipeline, RouterConfig
from voice_audit.simulate import GeneratorConfig, generate_dataset
from voice_audit.sink import write_violations_jsonl


def _resolve_repo_config(relative_path: str) -> Path:
    cwd_candidate = Path(relative_path)
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[2] / relative_path


def default_policy_path() -> Path:
    """Resolve the default starter policy path regardless of working directory."""
    return _resolve_repo_config("policies/default_policy.yaml")


def default_lexicon_path() -> Path:
    """Resolve the default starter lexicon path regardless of working directory."""
    return _resolve_repo_config("policies/default_lexicon.yaml")


def _summarize_params(rule: Rule) -> str:
    params = rule.params
    if isinstance(params, WithinFirstNTurnsParams):
        return f"tag={params.tag}, n={params.n}, speaker={params.speaker}"
    if isinstance(params, MustPrecedeParams):
        flag = (
            f", meta_flag={params.meta_satisfied_flag}"
            if params.meta_satisfied_flag
            else ""
        )
        return f"{params.prerequisite_tag} -> {params.target_tag}{flag}"
    if isinstance(params, NeverAfterParams):
        tags = ", ".join(params.forbidden_tags)
        return f"after {params.trigger_tag} forbid [{tags}] (grace={params.grace_turns})"
    if isinstance(params, RespondWithinKTurnsParams):
        return f"{params.trigger_tag} -> {params.response_tag} within k={params.k}"
    if isinstance(params, AllowedHoursParams):
        return f"{params.start_time}-{params.end_time} ({params.timezone_meta_key})"
    if isinstance(params, ForbiddenPatternParams):
        vals = ",".join(params.validators) if params.validators else "none"
        return f"speaker={params.speaker}, validators=[{vals}]"
    if isinstance(params, SemanticParams):
        band = f", judge_band={list(params.judge_band)}" if params.judge_band else ""
        return f"tag={params.tag}, min_conf={params.min_confidence}{band}"
    return repr(params)


def format_policy_summary(policy: Policy) -> str:
    """Format a human-readable summary of a validated Policy."""
    enabled_count = sum(1 for r in policy.rules if r.enabled)
    lines = [
        f"Policy: {policy.policy_id} (version {policy.version})",
        f"Rules: {len(policy.rules)} total, {enabled_count} enabled",
    ]
    if policy.description:
        lines.append(f"Description: {policy.description}")
    lines.append("")
    for idx, rule in enumerate(policy.rules, start=1):
        status = "enabled" if rule.enabled else "disabled"
        lines.append(
            f"  {idx}. [{rule.severity.upper()}] {rule.id} "
            f"({rule.type}, {status}) -> {_summarize_params(rule)}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for policy inspection."""
    parser = argparse.ArgumentParser(
        prog="voice_audit",
        description=(
            "Voice Agent Safety & Invariant Verification CLI "
            "(subcommands: 'run', 'bench', 'audit <events.jsonl>')"
        ),
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=default_policy_path(),
        help="Path to declarative YAML policy file",
    )
    return parser


def build_run_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the `run` sample-profile command."""
    parser = argparse.ArgumentParser(
        prog="voice_audit run",
        description="Run the offline sample audit (~10k calls) and emit out/report.html.",
    )
    parser.add_argument("--policy", type=Path, default=default_policy_path())
    parser.add_argument("--lexicon", type=Path, default=default_lexicon_path())
    parser.add_argument("--calls", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("out/report.html"))
    return parser


def build_bench_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the `bench` day-scale benchmark command."""
    parser = argparse.ArgumentParser(
        prog="voice_audit bench",
        description="Run the offline 100k-call day-scale benchmark and print all metrics.",
    )
    parser.add_argument("--policy", type=Path, default=default_policy_path())
    parser.add_argument("--lexicon", type=Path, default=default_lexicon_path())
    parser.add_argument("--calls", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-rate", type=float, default=0.015)
    return parser


def _run_sample_command(argv: Sequence[str]) -> int:
    parser = build_run_parser()
    args = parser.parse_args(list(argv))
    try:
        run_sample_profile(
            policy_path=args.policy,
            lexicon_path=args.lexicon,
            output_html=args.out,
            num_calls=args.calls,
            seed=args.seed,
        )
    except (PolicyError, LexiconError, ValueError, OSError) as exc:
        print(f"Sample run failed: {exc}", file=sys.stderr)
        return 1
    return 0


def _run_bench_command(argv: Sequence[str]) -> int:
    parser = build_bench_parser()
    args = parser.parse_args(list(argv))
    try:
        run_benchmark(
            policy_path=args.policy,
            lexicon_path=args.lexicon,
            num_calls=args.calls,
            seed=args.seed,
            base_rate=args.base_rate,
        )
    except (PolicyError, LexiconError, ValueError, OSError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1
    return 0


def build_audit_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for the `audit` subcommand."""
    parser = argparse.ArgumentParser(
        prog="voice_audit audit",
        description="Audit a JSONL event stream and emit violation verdicts as JSONL.",
    )
    parser.add_argument(
        "events_path",
        type=Path,
        help="Path to input JSONL file of call events",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        default=default_policy_path(),
        help="Path to declarative YAML policy file",
    )
    parser.add_argument(
        "--lexicon",
        type=Path,
        default=default_lexicon_path(),
        help="Path to YAML lexicon config file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output JSONL path (defaults to stdout)",
    )
    parser.add_argument(
        "--shards",
        type=int,
        default=1,
        help="Number of worker shards partitioned by call_id (default: 1)",
    )
    parser.add_argument(
        "--reorder-window",
        type=int,
        default=16,
        help="Maximum per-call out-of-order sequence window (default: 16)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Optional event-time call inactivity timeout in seconds",
    )
    parser.add_argument(
        "--mode",
        choices=("lexicon", "routed"),
        default="lexicon",
        help="Annotation pipeline mode: 'lexicon' (default) or 'routed' (lexicon+classifier+StubJudge)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic seed for classifier training and audit sampling in routed mode",
    )
    return parser


def _run_audit(argv: Sequence[str]) -> int:
    parser = build_audit_parser()
    args = parser.parse_args(list(argv))
    try:
        policy = load_policy(args.policy)
        lexicon = load_lexicon(args.lexicon)
        annotator = LexiconAnnotator(config=lexicon)
        events = list(iter_events_jsonl(args.events_path))
        if args.mode == "routed":
            train_ds = generate_dataset(
                "train",
                700,
                seed=args.seed,
                config=GeneratorConfig(default_violation_rate=0.05),
            )
            dev_ds = generate_dataset(
                "dev",
                300,
                seed=args.seed,
                config=GeneratorConfig(default_violation_rate=0.05),
            )
            clf = train_from_datasets(
                train_ds, dev_ds, config=ClassifierConfig(seed=args.seed)
            )
            pipeline = RoutedAuditPipeline(
                policy,
                annotator,
                clf,
                judge=StubJudge(),
                config=RouterConfig(seed=args.seed),
            )
            violations = pipeline.audit_stream(events).violations
        else:
            config = EngineConfig(
                reorder_window_events=args.reorder_window,
                call_timeout_sec=args.timeout,
            )
            violations, _stats = audit_events(
                events,
                policy,
                annotator,
                config=config,
                num_shards=args.shards,
            )
    except (PolicyError, LexiconError, StreamInputError, TypeError, ValueError) as exc:
        print(f"Audit failed: {exc}", file=sys.stderr)
        return 1

    destination = sys.stdout if args.out is None or str(args.out) == "-" else args.out
    write_violations_jsonl(violations, destination)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch `run`, `bench`, `audit`, or print the validated policy summary."""
    argv_list = list(sys.argv[1:] if argv is None else argv)
    if argv_list:
        if argv_list[0] == "audit":
            return _run_audit(argv_list[1:])
        if argv_list[0] == "run":
            return _run_sample_command(argv_list[1:])
        if argv_list[0] == "bench":
            return _run_bench_command(argv_list[1:])

    parser = build_parser()
    args = parser.parse_args(argv_list)
    try:
        policy = load_policy(args.policy)
    except PolicyError as exc:
        print(f"Policy validation failed: {exc}", file=sys.stderr)
        return 1
    print(format_policy_summary(policy))
    return 0
