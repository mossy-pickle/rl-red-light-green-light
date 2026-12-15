import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
E2 = (0.1, 0.2, 0.4, 0.8, 1.5)
TINY = ((7.9, 8.0, 29.0, 29.1),)
N = 2500
RUNS = {"P-straight6-x-vy": (dict(chicane=TINY), "vy", None, "x", 42.93),
        "Q-chic-x-vy-y": (dict(), "vy", None, "x", 47.53),
        "R-chic-gap-vy-path": (dict(progress="path"), "vy", None, "gap", 47.53),
        "S-chic-gap-spd-path": (dict(progress="path"), "speed", E2, "gap", 47.53),
        "T-chic-x-spd-path": (dict(progress="path"), "speed", E2, "x", 47.53)}

def run(name):
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    from rlgl.agents import configure_state
    phys, sf, edges, lat, ts = RUNS[name]
    configure_state(sf, edges, lat)
    cfg = Config().with_physics(**phys)
    train_phase(cfg, BASE, ts, 0, os.path.join(OUT, name), N, cfg.agent.eps_base, tag="base")
    return name

def summary(name):
    rows = list(csv.DictReader(open(os.path.join(OUT, name, "log.csv"))))
    out = []
    for team in ("blue", "orange"):
        r = [x for x in rows if x["team"] == team]
        out.append(team[:4] + " " + " ".join("%.2f" % np.mean([float(x["finish_rate"]) for x in r[a:a + 250]])
                                             for a in range(0, N, 250)))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(run, RUNS))
    for n in RUNS:
        print(n)
        for line in summary(n):
            print("  ", line)
