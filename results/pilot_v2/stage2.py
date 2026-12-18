"""Stage 2, on the penalty_late game. Decided before running:
  hidden ice  useful if it hurts at first more than visible ice AND agents still improve on it
  forget      kept vs emptied Dyna-Q model, compared by mean exam score over the phase
  bridge      no sideways head start; works if >= 0.3 of Q-learning's outer lanes finish
  T1.5        T1.5-trained vs CONTROL-trained, both tested on T1.5
PYTHONPATH=.:results/pilot_v2 .venv/bin/python results/pilot_v2/stage2.py"""
from common import *
A = "penalty_late"
RUNS = [("ICE-mid-0.6", True), ("ICE-mid-0.6", False), ("HIDDEN-ICE-0.6", True), ("HIDDEN-ICE-0.6", False), ("BRIDGE-wide", True), ("T1.5", True)]
def report():
    with ProcessPoolExecutor(9) as ex:
        X = dict(ex.map(cross, [(A, s, src, v) for s in SEEDS for src, v in (("CONTROL/ft", "T1.5"), ("T1.5/ft", "T1.5"), ("CONTROL/ft", "ICE-mid-0.6"), ("ICE-mid-0.6/ft", "ICE-mid-0.6"), ("CONTROL/ft", "HIDDEN-ICE-0.6"), ("HIDDEN-ICE-0.6/ft", "HIDDEN-ICE-0.6"))]))
    E = lambda w, t, k="finish_rate": np.array([log(folder(A, s, w), t, k, "exam.csv") for s in SEEDS])
    ti = {"blue": 0, "orange": 1}
    print("\nEXAM CURVES (episodes 0, 250, ... 3000), mean of 8 seeds")
    for w in ["CONTROL/ft"] + [v + ("/ft" if k else "/forget") for v, k in RUNS]:
        for t, l in (("blue", "Q"), ("orange", "D")):
            print(f"  {w:22s}{l} {E(w,t).mean(0).round(2).tolist()} mean {E(w,t)[:,1:].mean():.2f}")
    print("\nADAPTATION: trained on the map minus trained on CONTROL, tested on the map")
    for v in ("T1.5", "ICE-mid-0.6", "HIDDEN-ICE-0.6"):
        for t, l in ((0, "Q"), (1, "D")):
            a, b = (np.array([X[(A, s, src, v)][t]["finish_rate"] for s in SEEDS]) for src in (v + "/ft", "CONTROL/ft"))
            print(f"  {v:15s}{l} {a.mean():.2f} vs {b.mean():.2f}: %+.2f p=%.3f" % perm(a - b))
    print("\nDYNA-Q MODEL: kept minus forgotten (exam score), and model error in the first 100 episodes")
    for v in ("ICE-mid-0.6", "HIDDEN-ICE-0.6"):
        k, f = E(v + "/ft", "orange"), E(v + "/forget", "orange")
        for nm, sl in (("ep 250-750", slice(1, 4)), ("whole phase", slice(1, None)), ("last 3 exams", slice(-3, None))):
            print(f"  {v:15s}{nm:13s} {k[:,sl].mean():.2f} vs {f[:,sl].mean():.2f}: %+.3f p=%.3f" % perm((k - f)[:, sl].mean(1)))
        kq, fq = E(v + "/ft", "blue"), E(v + "/forget", "blue")
        print(f"  {v:15s}Q-learning in the same two runs (should be ~0): %+.3f p=%.3f" % perm((kq - fq)[:, 1:].mean(1)))
        print(f"  {v:15s}model error kept {np.mean([log(folder(A,s,v+'/ft'),'orange','model_error')[:100].mean() for s in SEEDS]):.2f}, CONTROL {np.mean([log(folder(A,s,'CONTROL/ft'),'orange','model_error')[:100].mean() for s in SEEDS]):.2f}")
        print(f"  {v:15s}D minus Q, whole phase: %+.3f p=%.3f" % perm((k - kq)[:, 1:].mean(1)))
    print("\nBRIDGE-wide outer lanes, no head start")
    for t, l in (("blue", "Q"), ("orange", "D")):
        o = E("BRIDGE-wide/ft", t, "outer_finish"); print(f"  {l} curve {o.mean(0).round(2).tolist()} | last 3 exams per seed {o[:,-3:].mean(1).round(2).tolist()}")
    q, d = (E("BRIDGE-wide/ft", t, "outer_finish")[:, -3:].mean(1) for t in ("blue", "orange")); print("  Q minus D, last 3 exams: %+.2f p=%.3f" % perm(q - d))
if __name__ == "__main__":
    if "--report" not in sys.argv:
        run([(ft, A, s, v, k) for s in SEEDS for v, k in RUNS], lambda r: [])
    report()
