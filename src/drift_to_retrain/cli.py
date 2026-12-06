"""Command line: ``drift-to-retrain demo`` and ``drift-to-retrain simulate``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .demo import gate_for_fleet, run_demo
from .simulate import SimConfig, simulate
from .stream import StreamConfig, make_stream


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="drift-to-retrain")
    sub = parser.add_subparsers(dest="cmd", required=True)

    demo = sub.add_parser("demo", help="multi-seed benchmark; writes charts and results.json")
    demo.add_argument("--out", default="docs")
    demo.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 11, 23, 99])
    demo.add_argument("--devices", type=int, default=500)
    demo.add_argument("--quick", action="store_true", help="1 seed, 150 devices (smoke test)")

    sim = sub.add_parser("simulate", help="one policy on one seed; prints lifecycle events")
    sim.add_argument("--policy", choices=["static", "scheduled", "managed"], default="managed")
    sim.add_argument("--seed", type=int, default=42)
    sim.add_argument("--devices", type=int, default=500)
    sim.add_argument("--registry", default=None, help="keep the model registry in this folder")

    args = parser.parse_args(argv)
    if args.cmd == "demo":
        seeds, devices = ([42], 150) if args.quick else (args.seeds, args.devices)
        res = run_demo(args.out, seeds=seeds, n_devices=devices)
        print(
            json.dumps(
                {"detectors": res["detectors"], "lifecycle": res["lifecycle"]},
                indent=2,
                default=str,
            )
        )
        print(f"wrote {args.out}/results.json, timeline.png, detectors.png, run_log.md")
        return 0

    stream = make_stream(StreamConfig(seed=args.seed, n_devices=args.devices))
    result = simulate(
        stream,
        SimConfig(policy=args.policy, gate=gate_for_fleet(args.devices)),
        registry_root=args.registry,
    )
    for e in result.events:
        print(f"day {e['day']:>3}  {e['event']:<17} {e.get('trigger', '')}")
    print(f"mean served AUC: {result.daily['auc'].mean():.3f}")
    return 0
