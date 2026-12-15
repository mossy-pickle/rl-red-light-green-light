import sys, os, csv, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, sys.argv[1])
OUT = os.path.dirname(os.path.abspath(__file__))
TINY = ((7.9, 8.0, 29.0, 29.1),)
N = 800
RUNS = {"Z1-straight6-stillprior": (dict(chicane=TINY), "x", 42.93),
        "Z2-chic-gap-path-stillprior": (dict(progress="path"), "gap", 47.53),
        "Z3-chic-x-y-stillprior": (dict(), "x", 47.53),
        "Z4-straight4-stillprior": (dict(chicane=()), "x", 42.93)}

def run(name):
    from rlgl import agents as A
    from rlgl.config import Config, BASE
    from rlgl.training import train_phase
    orig = A.QAgent.__init__
    def init(self, *a, **k):                     # untried STILL slightly preferred
        orig(self, *a, **k)
        for row in self.Q:
            row[A.STILL] += 0.01
    A.QAgent.__init__ = init
    phys, lat, ts = RUNS[name]
    A.configure_state("vy", None, lat)
    cfg = Config().with_physics(**phys)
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
    with ProcessPoolExecutor(4) as ex:
        list(ex.map(run, RUNS))
    for n in RUNS:
        print(n)
        for line in summary(n):
            print("  ", line)
