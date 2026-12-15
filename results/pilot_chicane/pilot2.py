import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
E1 = (0.1, 0.3, 0.6, 1.0, 1.5)
E2 = (0.1, 0.2, 0.4, 0.8, 1.5)
TINY = ((7.9, 8.0, 29.0, 29.1),)
RUNS = {"A-straight6-E1": (dict(chicane=TINY), E1, 42.93),
        "B-straight6-E2": (dict(chicane=TINY), E2, 42.93),
        "C-chic-y-E1": (dict(), E1, 47.53),
        "D-chic-path-E1": (dict(progress="path"), E1, 47.53),
        "E-chic-path-E2": (dict(progress="path"), E2, 47.53),
        "F-straight4-E1": (dict(chicane=()), E1, 42.93)}

def run(name):
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    from rlgl.agents import configure_state
    phys, edges, ts = RUNS[name]
    configure_state("speed", edges)
    cfg = Config().with_physics(**phys)
    train_phase(cfg, BASE, ts, 0, os.path.join(OUT, name), 800, cfg.agent.eps_base, tag="base")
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
    with ProcessPoolExecutor(6) as ex:
        list(ex.map(run, RUNS))
    for n in RUNS:
        print(n)
        for line in summary(n):
            print("  ", line)
