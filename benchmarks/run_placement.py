"""Run an existing benchmark script with a chosen TTIR pass placement."""
import argparse
from pathlib import Path
import runpy
import sys

from test_utils import PLACEMENTS, pass_placement


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("placement", choices=PLACEMENTS)
    parser.add_argument("script", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    script = args.script.resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script), *args.args]
    with pass_placement(args.placement):
        runpy.run_path(str(script), run_name="__main__")
