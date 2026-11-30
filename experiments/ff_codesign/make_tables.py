"""Generate the markdown tables used in the co-design reports directly from results/codesign/*/*.json (validation only)."""
import glob, json, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "codesign"
SEEDS = (42, 43, 44, 45, 46)


def runs(group, tag):
    out = {}
    for f in glob.glob(str(RES / group / f"{tag}_seed*.json")):
        r = json.load(open(f)); out[r["cfg"]["seed"]] = r
    return out


def metric(r, name):
    E = r["epochs"]; n = r["cfg"]["epochs"]
    if name == "l1": return E[n - 1]["val_acc"]["layer1_only"]
    if name == "l2only": return E[-1]["val_acc"]["layer2_only"]
    if name == "all_final": return E[-1]["val_acc"]["all"]
    if name == "all_best": return r["best"]["all"]["val_acc"]
    if name == "best_epoch": return r["best"]["all"]["epoch"]
    if name == "best_policy":                       # validation-selected scoring policy (max of layer1-only / all-best)
        return max(E[n - 1]["val_acc"]["layer1_only"], r["best"]["all"]["val_acc"])
    if name == "l1_pair": return E[n - 1]["diag"][0]["pair_correct_pct"]
    if name == "l2_pair": return E[-1]["diag"][1]["pair_correct_pct"]
    if name == "l1_gap": return E[n - 1]["diag"][0]["gap"]
    if name == "l2_gap": return E[-1]["diag"][1]["gap"]
    if name == "l2_loss": return E[-1]["local_loss"]
    if name == "updates": return r["total_updates"]
    if name == "secs": return r["train_seconds"]
    raise KeyError(name)


def cell(rs, name):
    v = [metric(rs[s], name) for s in SEEDS if s in rs]
    if not v: return "–"
    return f"{st.mean(v):.1f} ± {st.stdev(v):.1f}" if len(v) > 1 else f"{v[0]:.1f}"


def table(title, rows, cols):
    print(f"\n**{title}**\n")
    print("| config | n | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|---:|" + "---:|" * len(cols))
    for label, group, tag in rows:
        rs = runs(group, tag)
        print(f"| {label} | {len(rs)} | " + " | ".join(cell(rs, c[0]) for c in cols) + " |")


COLS = [("l1", "layer-1-only val %"), ("all_best", "all-layer val % (best L2 epoch)"), ("all_final", "all-layer val % (last epoch)"),
        ("l2only", "layer-2-only val % (last)"), ("l2_pair", "L2 pos>neg pairs %"), ("l2_loss", "L2 local loss")]

if __name__ == "__main__":
    table("F2 training budget (baseline, SGD 0.01, θ=2, L2-norm), epochs per layer", [(f"{e} epochs", "budget", f"F2_budget{e}") for e in (5, 10, 20, 40, 60)], COLS)
    table("Optimizer / step size (5 epochs per layer)", [
        ("SGD 0.01 (baseline)", "budget", "F2_budget5"), ("SGD 0.02", "sgdlr", "F2c_sgd0.02_e5"), ("SGD 0.03", "sgdlr", "F2c_sgd0.03_e5"),
        ("SGD 0.05", "sgdlr", "F2c_sgd0.05_e5"), ("SGD 0.07", "tuned", "T_thr_lr0.07_e5"), ("SGD 0.1", "optim", "F2b_sgd0.1_e5"),
        ("SGD+mom0.9 lr0.003", "sgdmom", "F2c_sgdmom0.9_lr0.003_e5"), ("SGD+mom0.9 lr0.01", "sgdmom", "F2c_sgdmom0.9_lr0.01_e5"),
        ("Adam 0.001", "optim", "F2b_adam0.001_e5"), ("Adam 0.003", "adam_more", "F2b_adam0.003_e5")], COLS)
    table("Optimizer / step size (20 epochs per layer)", [
        ("SGD 0.01 (baseline)", "budget", "F2_budget20"), ("SGD 0.02", "sgdlr", "F2c_sgd0.02_e20"), ("SGD 0.03", "sgdlr", "F2c_sgd0.03_e20"),
        ("SGD 0.05", "sgdlr", "F2c_sgd0.05_e20"), ("SGD 0.1", "optim", "F2b_sgd0.1_e20"), ("SGD+mom0.9 lr0.003", "sgdmom", "F2c_sgdmom0.9_lr0.003_e20"),
        ("Adam 0.001", "optim", "F2b_adam0.001_e20")], COLS)
    for e in (5, 20):
        rows = [(f"threshold, SGD 0.01", "budget", f"F2_budget{e}")]
        for a in (0.25, 0.5, 1.0, 2.0):
            rows.append((f"SymBa α={a}", "symba", f"F4_symba_a{a}_e{e}"))
        for a in (4.0, 8.0):
            rows.append((f"SymBa α={a}", "symba_big", f"F4_symba_a{a}_e{e}"))
        table(f"F4 SymBa vs threshold loss, SGD lr 0.01, {e} epochs per layer", rows, COLS)
    table("F4 SymBa vs threshold loss, Adam 0.001, 5 epochs per layer", [("threshold", "optim", "F2b_adam0.001_e5")] +
          [(f"SymBa α={a}", "symba_adam", f"F4a_symba_a{a}_adam_e5") for a in (0.25, 0.5, 1.0, 2.0)], COLS)
    table("F5 normalisation (SGD 0.01, 5 / 20 epochs)", [("L2 (baseline) e5", "budget", "F2_budget5"), ("fixed c=1/√θ e5", "norm", "F5_fixed_e5"), ("none e5", "norm", "F5_none_e5"),
          ("L2 (baseline) e20", "budget", "F2_budget20"), ("fixed e20", "norm", "F5_fixed_e20"), ("none e20", "norm", "F5_none_e20")], COLS)
    table("F5 normalisation (Adam 0.001, 5 epochs)", [("L2 (baseline)", "optim", "F2b_adam0.001_e5"), ("fixed c=1/√θ", "norm_adam", "F5a_fixed_adam_e5"), ("none", "norm_adam", "F5a_none_adam_e5")], COLS)
    table("F5 normalisation at tuned step size (5 / 20 epochs)", [("thr SGD0.05 L2", "sgdlr", "F2c_sgd0.05_e5"), ("thr SGD0.05 fixed", "tuned", "T_thr_lr0.05_fixed_e5"),
          ("SymBa α4 L2", "symba_big", "F4_symba_a4.0_e5"), ("SymBa α4 fixed", "tuned", "T_symba4_fixed_e5"),
          ("thr SGD0.05 L2 e20", "sgdlr", "F2c_sgd0.05_e20"), ("thr SGD0.05 fixed e20", "tuned", "T_thr_lr0.05_fixed_e20"),
          ("SymBa α4 L2 e20", "symba_big", "F4_symba_a4.0_e20"), ("SymBa α4 fixed e20", "tuned", "T_symba4_fixed_e20")], COLS)
    table("C public-offset negatives vs baseline sampler stream", [("SGD0.01 baseline", "budget", "F2_budget5"), ("SGD0.01 public offset", "pubneg", "C_public_offset_e5"),
          ("Adam baseline", "optim", "F2b_adam0.001_e5"), ("Adam public offset", "base_adam_pubneg", "Ca_public_offset_adam_e5")], COLS)
