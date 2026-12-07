"""Find the langleak-bench checkout: the detector, the language tables and the server helper live there.

It is looked for in this order: the folder named by the environment variable LANGLEAK_BENCH, then a folder
`langleak-bench` next to this repository. Importing this module puts that folder and its eval/ folder on the
module path, so that `import lfcore`, `import lfserver` and `import detect` work from the scripts here.

The paths to the model and the servers are read from `local.json` of that checkout (or from the file named by
LANGFIX_LOCAL), and the tools write their files into its `data/` folder, where the benchmark's variants look
for them.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def find():
    if os.path.exists(os.path.join(HERE, "lfcore.py")):   # both parts in one tree
        return HERE
    for p in (os.environ.get("LANGLEAK_BENCH"), os.path.join(os.path.dirname(HERE), "langleak-bench")):
        if p and os.path.exists(os.path.join(p, "lfcore.py")):
            return os.path.abspath(p)
    sys.exit("langleak-bench not found: clone it next to this folder, or set LANGLEAK_BENCH to its path")


BENCH = find()
for _p in (os.path.join(BENCH, "eval"), BENCH):
    if _p not in sys.path:
        sys.path.insert(0, _p)
