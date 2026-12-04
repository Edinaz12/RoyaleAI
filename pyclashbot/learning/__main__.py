"""Offline model tools: python -m pyclashbot.learning --help."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pyclashbot.learning.agent import Agent
from pyclashbot.learning.experts import DEFAULT_PROFILE
from pyclashbot.learning.session import load_episode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Create an initial CPU policy without an emulator")
    init.add_argument("--output", type=Path, required=True)
    source = init.add_mutually_exclusive_group()
    source.add_argument("--profile", type=Path, default=DEFAULT_PROFILE, help="Fitted replay placement profile")
    source.add_argument("--no-experts", action="store_true", help="Start a matched baseline without the replay prior")
    source.add_argument("--snapshot", type=Path, help="Start from a trained portable NPZ snapshot")
    export = sub.add_parser("export", help="Export a compact policy for play or further training")
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    info = sub.add_parser("info", help="Show actual training counters")
    info.add_argument("model", type=Path)
    train = sub.add_parser("train", help="Repeat a PPO update from its archived policy and episode")
    train.add_argument("--model", type=Path, required=True)
    train.add_argument("--episode", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    sim = sub.add_parser("simulate", help="Train or evaluate in RoyaleSim without a game installation")
    sim.add_argument("--directory", type=Path, default=Path("royaleai-data"))
    sim.add_argument("--battles", type=int, default=2)
    sim.add_argument("--opponent", choices=("random", "simple", "strategic", "self"), default="random")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--matchup", choices=("mirror", "giant", "hog"), default="mirror")
    sim.add_argument("--archers", choices=("normal", "evo", "mixed"), default="mixed")
    sim.add_argument("--evaluate", action="store_true", help="Freeze the saved policy for evaluation")
    args = parser.parse_args()
    if args.command in ("init", "train", "export") and args.output.exists():
        parser.error("Output exists; choose a new path to keep existing models.")
    if args.command == "simulate":
        from pyclashbot.learning.simulator import simulate

        print(
            json.dumps(
                simulate(
                    args.directory,
                    args.battles,
                    args.opponent,
                    args.seed,
                    evaluate=args.evaluate,
                    archers=args.archers,
                    matchup=args.matchup,
                ),
                indent=2,
            )
        )
    elif args.command == "init":
        agent = (
            Agent.from_snapshot(args.snapshot)
            if args.snapshot
            else Agent(profile=None if args.no_experts else args.profile)
        )
        agent.save(args.output)
        print(f"Initial CPU policy saved: {args.output}")
    elif args.command == "export":
        Agent.load(args.model).export_snapshot(args.output)
    elif args.command == "info":
        agent = Agent.load(args.model)
        print(
            json.dumps(
                {
                    "policy_id": agent.policy_id,
                    "updates": agent.updates,
                    "battles": agent.battles,
                    "decisions": agent.decisions,
                    "device": "cpu",
                },
                indent=2,
            )
        )
    else:
        agent = Agent.load(args.model)
        metrics = agent.update(load_episode(args.episode))
        agent.save(args.output)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
