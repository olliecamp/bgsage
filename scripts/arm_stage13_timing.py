# SPDX-License-Identifier: MPL-2.0
"""Temporary (ARM parity harness): time the production model on fixed money-benchmark positions."""
import os, sys, time, hashlib, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_money import DEFAULT_DATASET, _read_dataset
from bgsage import BgBotAnalyzer
from bgsage.weights import PRODUCTION_MODEL

d = _read_dataset(DEFAULT_DATASET)["decisions"]
chk = [x for x in d if x["kind"] == "checker"]
cub = [x for x in d if x["kind"] == "cube"]
PLAN = {"1ply": (300, 100, 41), "2ply": (100, 40, 131), "3ply": (20, 10, 701), "truncated1": (6, 4, 2311)}
print(f"{platform.machine()} model={PRODUCTION_MODEL} cpus={os.cpu_count()}")
for threads in (1, os.cpu_count()):
    for lvl, (nc, nb, s) in PLAN.items():
        a = BgBotAnalyzer(eval_level=lvl, parallel_threads=threads)
        h = hashlib.sha256()
        t0 = time.perf_counter()
        for x in chk[3::s][:nc]:
            r = a.checker_play(x["board"], *x["dice"], cube_value=x["cube_value"], cube_owner=x["cube_owner"])
            h.update(repr(tuple(r.moves[0].board)).encode())
        tc = time.perf_counter() - t0
        t0 = time.perf_counter()
        for x in cub[1::max(1, s // 7)][:nb]:
            r = a.cube_action(x["board"], cube_value=x["cube_value"], cube_owner=x["cube_owner"])
            h.update(r.optimal_action.encode())
        tb = time.perf_counter() - t0
        print(f"t{threads:<2d} {lvl:10s} checker {nc:3d} pos {tc:8.2f}s ({1000*tc/nc:8.1f} ms/pos)  "
              f"cube {nb:3d} pos {tb:7.2f}s ({1000*tb/nb:8.1f} ms/pos)  picks {h.hexdigest()[:10]}", flush=True)
