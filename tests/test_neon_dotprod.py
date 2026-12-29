# SPDX-License-Identifier: MPL-2.0
"""On AArch64 the INT8 kernels use SDOT when the CPU has it. The portable
path (BGSAGE_NO_DOTPROD=1) must give bit-identical results."""
from pathlib import Path
import os
import platform
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(
    platform.machine().lower() not in ("aarch64", "arm64"), reason="AArch64 only")

SCRIPT = r"""
import sys
sys.path[:0] = [{python!r}, {build!r}]
from bgsage import BgBotAnalyzer, STARTING_BOARD, WeightConfig
CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
out = []
for level in ("1ply", "2ply", "3ply"):
    a = BgBotAnalyzer(weights=WeightConfig.from_model({model!r}), eval_level=level)
    for board, dice in ((STARTING_BOARD, (3, 1)), (CONTACT, (6, 5)), (CONTACT, (1, 1))):
        r = a.checker_play(board, *dice)
        out.append([(m.board, m.equity) for m in r.moves])
    c = a.cube_action(CONTACT)
    out.append((c.equity_nd, c.equity_dt, c.equity_dp))
print(repr(out))
"""


def _run(model, portable):
    env = dict(os.environ)
    env.pop("BGSAGE_NO_DOTPROD", None)
    if portable:
        env["BGSAGE_NO_DOTPROD"] = "1"
    code = SCRIPT.format(python=str(ROOT / "python"), build=str(ROOT / "build"), model=model)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                          text=True, check=True).stdout


@pytest.mark.parametrize("model", ["stage13", "stage14"])
def test_sdot_and_portable_int8_paths_agree(model):
    sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]
    from bgsage import WeightConfig
    try:
        WeightConfig.from_model(model).validate()
    except FileNotFoundError:
        pytest.skip(f"{model} weights not present")
    assert _run(model, portable=False) == _run(model, portable=True)
