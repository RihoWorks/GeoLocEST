"""web/app.js: kas punkt on otsitava ala sees (selle järgi peidetakse näidised). Vajab Node.js-i.

  python tests/test_web.py
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "web" / "app.js"


def in_ring_code():
    m = re.search(r"const inRing = .*?\n\}, false\);", APP.read_text("utf-8"), re.S)
    assert m, "inRing puudub app.js-ist"
    return m[0]


def test_in_ring():
    square = [[58, 26], [58, 27], [59, 27], [59, 26]]
    ell = [[0, 0], [0, 4], [1, 4], [1, 1], [4, 1], [4, 0]]  # L-kujuline ala
    cases = [([58.5, 26.5], square, True), ([57.9, 26.5], square, False), ([58.5, 27.1], square, False),
             ([0.5, 3], ell, True), ([3, 0.5], ell, True), ([3, 3], ell, False)]
    js = in_ring_code() + f"\nconsole.log(JSON.stringify({json.dumps(cases)}.map(([p, r]) => inRing(p, r))));"
    out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [c[2] for c in cases], out


if __name__ == "__main__":
    if shutil.which("node") is None:
        print("vahele: Node.js puudub")
        sys.exit(0)
    test_in_ring()
    print("ok  test_in_ring\n1 test läbitud")
