"""Run a named plaintext experiment group in parallel; one JSON per run under results/codesign/<group>/ (never overwritten)."""
import json, multiprocessing as mp, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
import ff_lab as L

SEEDS = (42, 43, 44, 45, 46)
OUT = Path(__file__).resolve().parents[2] / "results" / "codesign"


def groups():
    g = {}
    # F0/F1/F2: baseline at 5 budgets (policies F1 come from the same weights)
    g["budget"] = [dict(seed=s, epochs=e, tag=f"F2_budget{e}") for e in (5, 10, 20, 40, 60) for s in SEEDS]
    # optimizer/lr diagnostic (hypothesis: SGD lr 0.01 is too small), validation only
    g["optim"] = [dict(seed=s, epochs=e, lr=lr, optimizer=o, tag=f"F2b_{o}{lr}_e{e}")
                  for (o, lr) in (("sgd", 0.1), ("adam", 0.001)) for e in (5, 20) for s in SEEDS]
    # SymBa: alpha grid on validation (sum-of-squares goodness scale)
    g["symba"] = [dict(seed=s, epochs=e, loss="symba", alpha=a, tag=f"F4_symba_a{a}_e{e}")
                  for a in (0.25, 0.5, 1.0, 2.0) for e in (5, 20) for s in SEEDS]
    # fixed public normalisation scale
    g["norm"] = [dict(seed=s, epochs=e, norm=n, tag=f"F5_{n}_e{e}")
                 for n in ("fixed", "none") for e in (5, 20) for s in SEEDS]
    # cheaper-than-Adam optimizers (MPC-aware): finer SGD lr grid and momentum
    g["sgdlr"] = [dict(seed=s, epochs=e, lr=lr, tag=f"F2c_sgd{lr}_e{e}")
                  for lr in (0.02, 0.03, 0.05) for e in (5, 20) for s in SEEDS]
    g["sgdmom"] = [dict(seed=s, epochs=e, lr=lr, momentum=0.9, tag=f"F2c_sgdmom0.9_lr{lr}_e{e}")
                   for lr in (0.003, 0.01) for e in (5, 20) for s in SEEDS]
    g["adam_more"] = [dict(seed=s, epochs=e, lr=lr, optimizer="adam", tag=f"F2b_adam{lr}_e{e}")
                      for lr in (0.003,) for e in (5,) for s in SEEDS]
    # loss / norm ablations in the CONVERGED (Adam 0.001) regime, so effects are not confounded by undertraining
    g["symba_adam"] = [dict(seed=s, epochs=5, optimizer="adam", lr=0.001, loss="symba", alpha=a, tag=f"F4a_symba_a{a}_adam_e5")
                       for a in (0.25, 0.5, 1.0, 2.0) for s in SEEDS]
    g["norm_adam"] = [dict(seed=s, epochs=5, optimizer="adam", lr=0.001, norm=n, tag=f"F5a_{n}_adam_e5")
                      for n in ("fixed", "none") for s in SEEDS]
    g["base_adam_pubneg"] = [dict(seed=s, epochs=5, optimizer="adam", lr=0.001, neg="public_offset", tag="Ca_public_offset_adam_e5") for s in SEEDS]
    g["symba_big"] = [dict(seed=s, epochs=e, loss="symba", alpha=a, tag=f"F4_symba_a{a}_e{e}")
                      for a in (4.0, 8.0) for e in (5, 20) for s in SEEDS]
    # tuned-regime ablations (predeclared after the lr / alpha sweeps; see ff_codesign_experiments.md)
    g["tuned"] = ([dict(seed=s, epochs=5, lr=0.07, tag="T_thr_lr0.07_e5") for s in SEEDS]
                  + [dict(seed=s, epochs=e, lr=0.05, norm="fixed", tag=f"T_thr_lr0.05_fixed_e{e}") for e in (5, 20) for s in SEEDS]
                  + [dict(seed=s, epochs=e, loss="symba", alpha=4.0, norm="fixed", tag=f"T_symba4_fixed_e{e}") for e in (5, 20) for s in SEEDS])
    g["tuned2"] = [dict(seed=s, epochs=5, lr=0.06, tag="T_thr_lr0.06_e5") for s in SEEDS]
    # FINALISTS: declared before any test number of a variant was looked at; test is evaluated once, at the
    # validation-selected epoch (all-layer policy) and for layer-1-only scoring.  Test never drives a choice.
    FIN = [("FIN0_baseline_sgd0.01", dict(epochs=5)),
           ("FIN1_tuned_thr_sgd0.05", dict(epochs=5, lr=0.05)),
           ("FIN2_tuned_thr_sgd0.05_fixednorm", dict(epochs=5, lr=0.05, norm="fixed")),
           ("FIN3_symba4_sgd0.01", dict(epochs=5, loss="symba", alpha=4.0)),
           ("FIN4_symba4_sgd0.01_fixednorm", dict(epochs=5, loss="symba", alpha=4.0, norm="fixed")),
           ("FIN5_baseline_sgd0.01_fixednorm", dict(epochs=5, norm="fixed")),
           ("FIN6_tuned_thr_sgd0.05_e20", dict(epochs=20, lr=0.05)),
           ("FIN7_tuned_thr_sgd0.05_fixednorm_e20", dict(epochs=20, lr=0.05, norm="fixed")),
           ("FIN8_adam0.001", dict(epochs=5, optimizer="adam", lr=0.001)),
           ("FIN9_adam0.001_fixednorm", dict(epochs=5, optimizer="adam", lr=0.001, norm="fixed")),
           ("FIN10_thr_sgd0.03", dict(epochs=5, lr=0.03)),
           ("FIN11_thr_sgd0.03_fixednorm", dict(epochs=5, lr=0.03, norm="fixed")),
           ("FIN12_thr_sgd0.03_e20", dict(epochs=20, lr=0.03)),
           ("FIN13_thr_sgd0.03_fixednorm_e20", dict(epochs=20, lr=0.03, norm="fixed"))]
    g["finalists"] = [dict(seed=s, final_test=True, tag=t, **kw) for t, kw in FIN for s in SEEDS]
    g["pubneg"] = [dict(seed=s, epochs=5, neg="public_offset", tag="C_public_offset_e5") for s in SEEDS]
    return g


def work(kw):
    torch.set_num_threads(1)
    cfg = L.Cfg(**{k: v for k, v in kw.items() if k != "group"})
    path = OUT / kw["group"] / f"{cfg.tag}_seed{cfg.seed}.json"
    if path.exists():
        return str(path) + " (exists, skipped)"
    r = L.run(cfg)
    L.save(r, path)
    return str(path)


if __name__ == "__main__":
    names = sys.argv[1:]
    jobs = []
    for n in names:
        jobs += [dict(group=n, **kw) for kw in groups()[n]]
    with mp.Pool(7) as pool:
        for r in pool.imap_unordered(work, jobs):
            print(r, flush=True)
