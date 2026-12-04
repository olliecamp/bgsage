import sys, json, time, hashlib
tree, threads = sys.argv[1], int(sys.argv[2]); levels = sys.argv[3:]
import os; sys.path[:0] = []
from bgsage import BgBotAnalyzer
W = json.load(open(os.path.join(os.path.dirname(__file__), "wide.json")))
N = {"1ply": 10, "2ply": 10, "3ply": 4, "truncated1": 2}
for lvl in levels:
    a = BgBotAnalyzer(eval_level=lvl, parallel_threads=threads)
    for roll, rows in W.items():
        die = int(roll[0]); h = hashlib.sha256(); times = []
        for n, board, cv, owner in rows[:N[lvl]]:
            t0 = time.perf_counter()
            r = a.checker_play(board, die, die, cube_value=cv, cube_owner=owner)
            times.append(time.perf_counter() - t0)
            h.update(repr([(m.board, m.equity, tuple(vars(m.probs).values())) for m in r.moves]).encode())
        print(f"{tree:6s} {lvl:10s} {roll} n={len(times)} mean {sum(times)/len(times):7.3f}s max {max(times):7.3f}s  {h.hexdigest()[:12]}", flush=True)
