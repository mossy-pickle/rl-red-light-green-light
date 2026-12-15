import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
E2 = (0.1, 0.2, 0.4, 0.8, 1.5)
TINY = ((7.9, 8.0, 29.0, 29.1),)
# name: (physics overrides, speed feature, edges, lateral, T_script)
RUNS = {"G-straight6-gap-vy": (dict(chicane=TINY), "vy", None, "gap", 42.93),
        "H-straight6-gap-spd": (dict(chicane=TINY), "speed", E2, "gap", 42.93),
        "I-chic-gap-vy-path": (dict(progress="path"), "vy", None, "gap", 47.53),
        "J-chic-gap-spd-path": (dict(progress="path"), "speed", E2, "gap", 47.53),
        "K-chic-gap-spd-y": (dict(), "speed", E2, "gap", 47.53),
        "L-chic-gap-vy-y": (dict(), "vy", None, "gap", 47.53)}

def run(name):
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    from rlgl.agents import configure_state
    phys, sf, edges, lat, ts = RUNS[name]
    configure_state(sf, edges, lat)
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
