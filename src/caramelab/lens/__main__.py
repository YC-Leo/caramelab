"""Command line: ``python -m caramelab.lens data.csv --target y --task regression --out report``."""

import argparse
import pandas as pd
from . import audit, Split, Calibration, Ambiguity, Representation, Sensitivity
from .adapters import ADAPTERS
from .modules import MODULES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m caramelab.lens", description="Statistics-only data audit")
    parser.add_argument("csv")
    parser.add_argument("--target")
    parser.add_argument("--task", choices=sorted(ADAPTERS))
    parser.add_argument("--time")
    parser.add_argument("--entity")
    parser.add_argument("--origin")
    parser.add_argument("--user", help="User key (recommendation and ranking)")
    parser.add_argument("--item", help="Item key (recommendation and ranking)")
    parser.add_argument("--target-available", help="Column with the time each label becomes available")
    parser.add_argument(
        "--deployment",
        choices=["exchangeable", "future", "new_entity", "known_entity_future", "new_entity_future", "descriptive"],
        help="How the data will be used; sets the split and the sampling basis",
    )
    parser.add_argument("--modules", nargs="+", choices=list(MODULES), help="Run only these modules (modular report)")
    parser.add_argument("--report-mode", choices=["comprehensive", "modular"], help="Override the report layout")
    parser.add_argument("--metadata", nargs="*", default=[])
    parser.add_argument("--split", choices=["auto", "iid", "forward", "group"], default="auto")
    parser.add_argument("--embargo")
    parser.add_argument("--out", default="lens_report")
    parser.add_argument("--stress-noise", action="store_true", help="Optional synthetic feature geometry stress")
    parser.add_argument("--report-view", choices=["guided", "full"], default="guided")
    parser.add_argument("--calibration", choices=["iid", "blocks", "groups"])
    parser.add_argument("--assume-exchangeable", action="store_true")
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--block-size", type=int, default=24)
    parser.add_argument("--no-ambiguity", action="store_true")
    parser.add_argument("--no-representation", action="store_true")
    parser.add_argument("--representation-permutations", type=int, default=0)
    parser.add_argument("--assume-iid-representation", action="store_true")
    parser.add_argument("--no-sensitivity", action="store_true")
    args = parser.parse_args(argv)
    roles = {"metadata": args.metadata}
    for key in ("time", "entity", "origin", "user", "item", "target_available"):
        if getattr(args, key):
            roles[key] = getattr(args, key)
    try:
        result = audit(
            pd.read_csv(args.csv),
            target=args.target,
            task=args.task,
            roles=roles,
            split=None if args.deployment else Split(args.split, embargo=args.embargo),
            deployment=args.deployment,
            modules=args.modules,
            stress_noise=args.stress_noise,
            ambiguity=None if args.no_ambiguity else Ambiguity(),
            sensitivity=None if args.no_sensitivity else Sensitivity(),
            representation=None
            if args.no_representation
            else Representation(
                permutations=args.representation_permutations, assume_iid=args.assume_iid_representation
            ),
            calibration=Calibration(
                mode=args.calibration,
                assume_exchangeable=args.assume_exchangeable,
                permutations=args.permutations,
                block_size=args.block_size,
            )
            if args.calibration
            else None,
        )
        result.to_bundle(args.out, view=args.report_view, mode=args.report_mode)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"caramelab.lens: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
