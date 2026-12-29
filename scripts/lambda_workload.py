# SPDX-License-Identifier: MPL-2.0
"""Temporary: per-call latency for the host app's Lambda workload.

  bot / resident move   2-ply checker_play
  analysis, hints, PR   3-ply checker_play, and 3-ply cube_action with 2-ply
                        per-roll details (the luck call)
  puzzle engineBest     truncated1 checker_play (rare)

Each (model, level, threads) runs in a fresh process, like a new Lambda
container: it reports the analyzer build time, the first call (cold) and then
mean / p50 / p95 / max over real-game positions from the money benchmark.

    python scripts/lambda_workload.py [models...]          # driver
"""
import json, os, statistics, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "scripts")]

JOBS = [  # (name, level, kind, n positions)
    ("bot move", "2ply", "checker", 200),
    ("analysis", "3ply", "checker", 60),
    ("luck/cube", "3ply", "cube_details", 40),
    ("puzzle", "truncated1", "checker", 6),
]

def worker(model, level, kind, n, threads):
    from benchmark_money import DEFAULT_DATASET, _read_dataset
    from bgsage import BgBotAnalyzer
    from bgsage.weights import WeightConfig
    d = _read_dataset(DEFAULT_DATASET)["decisions"]
    pool = [x for x in d if x["kind"] == ("checker" if kind == "checker" else "cube")]
    step = max(1, len(pool) // n)
    pos = pool[7::step][:n]
    t0 = time.perf_counter()
    a = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level=level, parallel_threads=threads)
    build = time.perf_counter() - t0
    times = []
    for x in pos:
        t0 = time.perf_counter()
        if kind == "checker":
            a.checker_play(x["board"], *x["dice"], cube_value=x["cube_value"], cube_owner=x["cube_owner"])
        else:
            a.cube_action(x["board"], cube_value=x["cube_value"], cube_owner=x["cube_owner"], incl_2ply_details=True)
        times.append(time.perf_counter() - t0)
    print(json.dumps({"build": build, "times": times}))

def main(models):
    import platform
    part = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("CPU part")), "?")
    chip = {"0xd0c": "Graviton2 (N1)", "0xd40": "Graviton3 (V1)", "0xd4f": "Graviton4 (V2)"}.get(part, part)
    print(f"{platform.machine()} {chip} cpus={os.cpu_count()}", flush=True)
    print(f"{'model':8s} {'job':10s} {'level':10s} thr {'build s':>8s} {'first ms':>9s} {'mean ms':>9s} {'p50':>8s} {'p95':>8s} {'max':>8s}")
    for model in models:
        for threads in [int(t) for t in os.environ.get("THREADS", "1,2").split(",")]:
            for name, level, kind, n in JOBS:
                if level == "truncated1" and threads == 1 and "THREADS" not in os.environ:
                    continue
                r = subprocess.run([sys.executable, __file__, "--worker", model, level, kind, str(n), str(threads)],
                                   capture_output=True, text=True)
                if r.returncode:
                    print(f"{model:8s} {name:10s} {level:10s} {threads:3d}  FAILED: {r.stderr.strip().splitlines()[-1][:90]}", flush=True)
                    break
                res = json.loads(r.stdout.strip().splitlines()[-1])
                t = [1000 * v for v in res["times"]]
                warm = sorted(t[1:])
                print(f"{model:8s} {name:10s} {level:10s} {threads:3d} {res['build']:8.2f} {t[0]:9.1f} "
                      f"{statistics.mean(warm):9.1f} {warm[len(warm)//2]:8.1f} {warm[int(len(warm)*0.95)]:8.1f} {warm[-1]:8.1f}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, model, level, kind, n, threads = sys.argv
        worker(model, level, kind, int(n), int(threads))
    else:
        main(sys.argv[1:] or ["stage11", "stage13", "stage14"])
