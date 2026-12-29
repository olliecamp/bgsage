"""Temporary CI check: time + hash Stage 13/14 outputs for one installed build."""
import gzip, hashlib, json, os, platform, sys, time
from bgsage import BgBotAnalyzer, WeightConfig
ds = sys.argv[1]
d = json.loads(gzip.decompress(open(ds, "rb").read()))["decisions"]
chk = [x for x in d if x["kind"] == "checker"]; cub = [x for x in d if x["kind"] == "cube"]
N = {"1ply": (1000, 200), "2ply": (150, 50), "3ply": (30, 15), "truncated1": (3, 2)}
print(platform.machine(), platform.processor(), os.cpu_count())
for model in ("stage13", "stage14"):
    for lvl, (nc, nb) in N.items():
        a = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level=lvl, parallel_threads=1)
        h = hashlib.sha256(); t0 = time.perf_counter()
        for x in chk[5::len(chk)//nc][:nc]:
            r = a.checker_play(x["board"], *x["dice"], cube_value=x["cube_value"], cube_owner=x["cube_owner"])
            h.update(repr([(m.board, m.equity) for m in r.moves]).encode())
        for x in cub[3::len(cub)//nb][:nb]:
            r = a.cube_action(x["board"], cube_value=x["cube_value"], cube_owner=x["cube_owner"])
            h.update(repr((r.equity_nd, r.equity_dt, r.equity_dp, r.optimal_action)).encode())
        print(f"{model} {lvl:10s} {time.perf_counter()-t0:8.2f}s {h.hexdigest()[:16]}", flush=True)
