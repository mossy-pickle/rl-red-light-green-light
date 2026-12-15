import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
TINY = ((7.9, 8.0, 29.0, 29.1),)
N = 800
RUNS = {"U-straight6-y150": (dict(chicane=TINY), "x", 150, 42.93),
        "V-straight6-y165": (dict(chicane=TINY), "x", 165, 42.93),
        "W-chic-gap-path-y150": (dict(progress="path"), "gap", 150, 47.53),
        "X-chic-gap-path-y165": (dict(progress="path"), "gap", 165, 47.53),
        "Y-straight4-y150": (dict(chicane=()), "x", 150, 42.93)}

def run(name):
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    from rlgl.agents import configure_state
    phys, lat, ymin, ts = RUNS[name]
    configure_state("vy", None, lat)
    cfg = Config().with_physics(**phys).with_agent(explore_yaw_min=float(ymin))
    train_phase(cfg, BASE, ts, 0, os.path.join(OUT, name), N, cfg.agent.eps_base, tag="base")
    return name

def summary(name):
    rows = list(csv.DictReader(open(os.path.join(OUT, name, "log.csv"))))
    out = []
    for team in ("blue", "orange"):
        r = [x for x in rows if x["team"] == team]
        out.append(team[:4] + " " + " ".join("%.2f" % np.mean([float(x["finish_rate"]) for x in r[a:a + 100]])
                                             for a in range(0, N, 100)))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex:
        list(ex.map(run, RUNS))
    for n in RUNS:
        print(n)
        for line in summary(n):
            print("  ", line)
