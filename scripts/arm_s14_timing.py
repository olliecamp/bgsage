# SPDX-License-Identifier: MPL-2.0
"""Temporary: time Stage 14 against Stage 13 on fixed money-benchmark positions
and on the widest 1-1 / 2-2 rolls. Models alternate within each level."""
import os, sys, time, platform
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_money import DEFAULT_DATASET, _read_dataset
from bgsage import BgBotAnalyzer, possible_moves
from bgsage.weights import WeightConfig

d = _read_dataset(DEFAULT_DATASET)["decisions"]
chk = [x for x in d if x["kind"] == "checker"]
cub = [x for x in d if x["kind"] == "cube"]
wide = {}
for die in (1, 2):
    seen, rows = set(), []
    for x in d:
        b = tuple(x["board"])
        if b in seen: continue
        seen.add(b)
        rows.append((len(possible_moves(list(b), die, die)), x))
    rows.sort(key=lambda t: -t[0])
    wide[die] = rows[:8]
    print(f"widest {die}-{die}: {[n for n, _ in rows[:8]]}")

NCPU = os.cpu_count()
print(f"{platform.machine()} cpus={NCPU}", flush=True)
analyzers = {}
def analyzer(model, lvl, threads):
    k = (model, lvl, threads)
    if k not in analyzers:
        analyzers[k] = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level=lvl, parallel_threads=threads)
    return analyzers[k]

def run(model, lvl, threads, checker, cube, dice=None):
    a = analyzer(model, lvl, threads)
    picks, t0 = [], time.perf_counter()
    for x in checker:
        d1, d2 = dice or x["dice"]
        r = a.checker_play(x["board"], d1, d2, cube_value=x["cube_value"], cube_owner=x["cube_owner"])
        picks.append(tuple(r.moves[0].board))
    tc = time.perf_counter() - t0
    t0 = time.perf_counter()
    for x in cube:
        picks.append(a.cube_action(x["board"], cube_value=x["cube_value"], cube_owner=x["cube_owner"]).optimal_action)
    return tc, time.perf_counter() - t0, picks

def compare(label, lvl, threads, checker, cube, dice=None):
    best = {}
    for rep in range(2):
        for model in (("stage13", "stage14") if rep == 0 else ("stage14", "stage13")):
            tc, tb, picks = run(model, lvl, threads, checker, cube, dice)
            if model not in best or tc + tb < sum(best[model][:2]):
                best[model] = (tc, tb, picks)
    s13, s14 = best["stage13"], best["stage14"]
    nc, nb = len(checker), len(cube)
    diff = sum(a != b for a, b in zip(s13[2], s14[2]))
    cell = lambda t, n: f"{1000 * t / n:9.1f}" if n else f"{'-':>9s}"
    print(f"{label:9s} {lvl:10s} t{threads}  checker ms/pos S13 {cell(s13[0], nc)} S14 {cell(s14[0], nc)} "
          f"x{s13[0] / max(s14[0], 1e-9):5.2f}   cube ms/pos S13 {cell(s13[1], nb)} S14 {cell(s14[1], nb)} "
          f"{'x%5.2f' % (s13[1] / max(s14[1], 1e-9)) if nb else '':6s}  picks differing {diff}/{nc + nb}", flush=True)

PLAN = {"1ply": (300, 100, 41), "2ply": (100, 40, 131), "3ply": (30, 15, 461), "4ply": (4, 3, 2903),
        "truncated1": (6, 4, 2311), "truncated2": (2, 2, 6007)}
for threads in (1, NCPU):
    for lvl, (nc, nb, s) in PLAN.items():
        if threads == 1 and lvl in ("4ply", "truncated2"): continue
        compare("benchmark", lvl, threads, chk[3::s][:nc], cub[1::max(1, s // 7)][:nb])
WIDE = {"1ply": 8, "2ply": 8, "3ply": 4, "4ply": 1, "truncated1": 2}
for lvl, n in WIDE.items():
    for die in (1, 2):
        compare(f"wide {die}-{die}", lvl, NCPU, [x for _, x in wide[die][:n]], [], dice=(die, die))
