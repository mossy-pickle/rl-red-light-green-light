import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
SHALLOW = ((-8.0, -4.8, 6.5, 7.5), (4.8, 8.0, 21.5, 22.5))
RUNS = {"S1-straight-4act": dict(chicane=()),
        "S2-straight-6act": dict(chicane=((7.9, 8.0, 29.0, 29.1),)),
        "S3-straight-6act-T86": dict(chicane=((7.9, 8.0, 29.0, 29.1),))}

def run(name):
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    cfg = Config().with_physics(**RUNS[name])
    d = os.path.join(OUT, name)
    train_phase(cfg, BASE, 42.93 if ("4act" in name or "T86" in name) else 47.53, 0, d, 800, cfg.agent.eps_base, tag="base")
    return name

def summary(name):
    rows = list(csv.DictReader(open(os.path.join(OUT, name, "log.csv"))))
    out = []
    for team in ("blue", "orange"):
        r = [x for x in rows if x["team"] == team]
        out.append(team[:4] + " " + " ".join("%.2f" % np.mean([float(x["finish_rate"]) for x in r[a:a + 100]])
                                             for a in range(0, 800, 100)))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(3) as ex:
        for n in ex.map(run, RUNS):
            pass
    for n in RUNS:
        print(n)
        for line in summary(n):
            print("  ", line)
