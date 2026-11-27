"""Launch MuJoCo-Warp sim eval.

Settings come from flags, or from a YAML/JSON file with ``--config``; flags
given alongside the file override it::

    uv run eval_policy.py --config configs/eval_openpi.yaml --num-worlds 2
"""

import sys

import tyro

from abc_minimal.config import SimEvalConfig
from abc_minimal.config_file import load_eval_config, pop_config_flag
from abc_minimal.eval_policy import main as eval_policy


def main():
    config_path, argv = pop_config_flag(sys.argv[1:])
    if config_path is None:
        eval_policy(tyro.cli(SimEvalConfig, args=argv))
        return
    print(f"[config] {config_path}", flush=True)
    eval_policy(tyro.cli(SimEvalConfig, args=argv, default=load_eval_config(config_path)))


if __name__ == "__main__":
    main()
