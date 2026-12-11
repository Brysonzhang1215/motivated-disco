"""Run a Sokoban diagnostic with the adapter shipped in the Runpod experiment."""
import argparse
from pathlib import Path
import runpy
import sys

import disco_experiments


def main():
    parser = argparse.ArgumentParser(usage="%(prog)s MODULE [MODULE_ARGS ...]")
    parser.add_argument("module")
    args = parser.parse_args(sys.argv[1:2])
    adapter = Path(__file__).resolve().parents[1] / "runpod_sokoban" / "disco_experiments"
    if not adapter.is_dir():
        parser.error(f"Missing experiment adapter at {adapter}")
    disco_experiments.__path__.insert(0, str(adapter))
    sys.argv = [args.module, *sys.argv[2:]]
    runpy.run_module(args.module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
