"""Command line entry point.

    hagd run --profile smoke                 # full pipeline for a profile
    hagd run --profile rtx6000 --models gpt2-small gpt2-medium --phases circuits report
    hagd report --profile rtx6000              # rebuild tables / figures from stored results
    hagd status --profile rtx6000              # list finished stages
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .config import CONFIG_DIR, load_config
from .pipeline import PHASES, Pipeline


def _overrides(args) -> dict:
    over: dict = {}
    if args.run_name:
        over["run_name"] = args.run_name
    if args.output_dir:
        over["output_dir"] = args.output_dir
    if args.no_hub:
        over["hub"] = {"enabled": False}
    if args.repo_id:
        over.setdefault("hub", {})["repo_id"] = args.repo_id
    for item in args.set or []:
        key, _, value = item.partition("=")
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        node = over
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    return over


def main(argv: list[str] | None = None) -> int:
    # less fragmentation for the multi-GB allocations of the 70B run (read when CUDA is first used)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    profiles = sorted(p.stem for p in CONFIG_DIR.glob("*.yaml"))
    ap = argparse.ArgumentParser(prog="hagd", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "status", "claims"):
        p = sub.add_parser(name)
        p.add_argument("--profile", default="smoke", help=f"profile name ({', '.join(profiles)}) or path to a YAML file")
        p.add_argument("--run-name", default=None)
        p.add_argument("--output-dir", default=None)
        p.add_argument("--repo-id", default=None, help="Hugging Face dataset repo for artifacts")
        p.add_argument("--no-hub", action="store_true", help="keep everything local")
        p.add_argument("--set", nargs="*", metavar="KEY=VALUE", help="override config values, e.g. transcoder.num_tokens=5e6")
        if name in ("run", "claims"):
            p.add_argument("--models", nargs="*", default=None, help="restrict to these model keys")
        if name == "run":
            p.add_argument("--phases", nargs="*", default=None, choices=PHASES)
        if name == "claims":
            from .claims import EXPERIMENTS

            p.add_argument("--experiments", nargs="*", default=None, choices=EXPERIMENTS,
                           help="claims experiments to run (default: claims.experiments)")
            p.add_argument("--report-only", action="store_true", help="only rebuild the claims report from stored results")
            p.add_argument("--v2", action="store_true",
                           help="HAGD v2: learned-gate pruning, results under claims_v2/ (config block claims_v2)")
            p.add_argument("--v3", action="store_true",
                           help="v3 claim tests on top of v2 (claims_v3 block: c16 size frontier, mean-ablation ACDC)")
    args = ap.parse_args(argv)
    cfg = load_config(args.profile, _overrides(args))
    if args.cmd == "claims" and (args.v2 or args.v3):  # the claims_v2 / v3 block on top (--set values still win)
        from .config import Cfg, deep_merge

        block = cfg.claims_v2.to_dict()
        if args.v3:
            block = deep_merge(block, cfg.claims_v3.to_dict())
        cfg = Cfg.wrap(deep_merge(deep_merge(cfg.to_dict(), block), _overrides(args)))
    if args.cmd in ("run", "claims") and args.models:
        cfg["models"] = [m for m in cfg.models if m in args.models] or list(args.models)
    if args.cmd == "claims":
        from .claims import Claims

        runner = Claims(cfg, args.experiments)
        if args.report_only:
            runner.report()
        else:
            runner.run()
        return 0
    pipe = Pipeline(cfg)
    if args.cmd == "run":
        pipe.run(args.phases, None)
    elif args.cmd == "report":
        pipe.phase_report()
    else:
        for rel in pipe.stages.all_done():
            print(rel)
    return 0


if __name__ == "__main__":
    sys.exit(main())
