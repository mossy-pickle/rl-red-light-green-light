"""Stage 1: does a time-out penalty (with or without a "behind" bit) make the time limit learnable?
PYTHONPATH=.:results/pilot_v2 .venv/bin/python results/pilot_v2/stage1.py"""
from common import *
def report():
    with ProcessPoolExecutor(9) as ex:
        jobs = [(a, s, src, v) for a in ARMS for s in SEEDS for src, v in
                (("base", "CONTROL"), ("base", "T1.0"), ("CONTROL/ft", "CONTROL"), ("CONTROL/ft", "T1.0"), ("T1.0/ft", "T1.0"), ("T1.0/ft", "CONTROL"))]
        X = dict(ex.map(cross, jobs))
    for a in ARMS:
        print(f"\n== {a}")
        for t, l in ((0, "Q"), (1, "D")):
            g = lambda src, v, k: np.array([X[(a, s, src, v)][t][k] for s in SEEDS])
            print(f" {l} base exam {g('base','CONTROL','finish_rate').mean():.2f} {g('base','CONTROL','finish_rate').round(2).tolist()} timeout {g('base','CONTROL','timeout').mean():.2f} time {np.nanmean(g('base','CONTROL','mean_finish_time')):.1f}s"
                  f" | in training: last 100 {np.mean([log(folder(a,s,'base'),('blue','orange')[t])[-100:].mean() for s in SEEDS]):.2f}")
            for src, v in (("CONTROL/ft", "CONTROL"), ("T1.0/ft", "CONTROL"), ("base", "T1.0"), ("CONTROL/ft", "T1.0"), ("T1.0/ft", "T1.0")):
                print(f"   trained {src:10s} tested {v:7s} finish {g(src,v,'finish_rate').mean():.2f} timeout {g(src,v,'timeout').mean():.2f} caught {g(src,v,'caught').mean():.2f} time {np.nanmean(g(src,v,'mean_finish_time')):.1f}s")
            print("   KEY tested on T1.0, T1.0-trained minus CONTROL-trained: %+.2f p=%.3f" % perm(g("T1.0/ft", "T1.0", "finish_rate") - g("CONTROL/ft", "T1.0", "finish_rate")))
if __name__ == "__main__":
    if "--report" not in sys.argv:
        run([(base, a, s) for s in SEEDS for a in ARMS],
            lambda r: [(ft, r[0], r[1], v) for v in ("CONTROL", "T1.0")] if r[2] == "base" else [])
    report()
