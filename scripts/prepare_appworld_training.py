#!/usr/bin/env python3
"""Write a reviewable training config; never enable it in the live instance."""
from __future__ import annotations

import argparse
from pathlib import Path

from ruamel.yaml import YAML
import _e2e_common as common


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("grpo", "reinforce_pp"), required=True)
    parser.add_argument("--min-rounds", type=int, default=1, help="complete groups (GRPO) or episodes (REINFORCE++) per update")
    args = parser.parse_args()
    if args.min_rounds < 1:
        parser.error("--min-rounds must be positive")
    config = common.Config()
    instance = Path(config.require("EDGETRL_INSTANCE"))
    backend = Path(config.require("EDGETRL_REPO"))
    yaml = YAML()
    settings = yaml.load((instance / "conf/config.yaml").read_text())
    template = yaml.load((backend / f"examples/appworld_pool2/{args.method}_instance_config.yaml").read_text())
    training = template["router"]["training"]
    training["policy_id"] = f"appworld-jiuwenswarm-{args.method}"
    training["policy_model_path"] = settings["router"]["model_path"]
    training["output_model_path"] = str(instance / "training" / args.method)
    training["min_rounds_to_train"] = args.min_rounds
    # JiuwenSwarm experiment settings: cost is measured at frozen benchmark
    # prices, with a $0.40 marginal value per additional success before caps.
    training["task_level_cost_weight"] = 0.5
    training["task_level_cost_ref"] = 0.20
    # The original trainer already owns admission, pause, worker dispatch,
    # publication, and restart. Use its normal round/group configuration.
    settings["router"]["training"] = training
    settings["router"]["training_enabled"] = True
    settings["inference"]["training_enabled"] = False
    target = instance / f"conf/config.{args.method}.yaml"
    if target.exists():
        raise SystemExit(f"Refusing to overwrite staged profile: {target}")
    with target.open("w") as handle:
        yaml.dump(settings, handle)
    print("Staged training config:", target)
    print("Live config.yaml is unchanged. Stop backend before explicitly activating this file.")


if __name__ == "__main__":
    main()
