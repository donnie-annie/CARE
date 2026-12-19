"""Connectivity Penalty Weight (lambda) Sensitivity Study for CARE on Starlink-264.

Tested weights: lambda in {0.0, 0.05, 0.1, 0.2, 0.3, 0.5} (default lambda = 0.2).
  - Reuses verified 3-seed default lambda=0.2 checkpoints (seeds 0, 20261, 20262).
  - Reuses verified lambda=0.0 seed=0 checkpoint from CARE w/o CR ablation.
  - Trains remaining (lambda, train_seed) pairs independently on continuous 350-slot
    Iridium-114 (1000 VNs x 50 Epochs, Cosine LR, independent val_seed=9999) and
    evaluates all models on Starlink-264 (eta=0.08, Migrate recovery, 5 matched test
    seeds [0, 1111, 2222, 3333, 4444]).
  - Seed-outer loop ensures a complete 6-point curve is ready after seed=0, then
    seeds 20261 and 20262 complete full 3-seed hierarchical mean +/- std error bars.
  - Metrics: SCR (%), LRC, Affected Services, Affected Events, Recovery Cost, LPR (%).
  - Outputs: CSV, JSON, IEEE LaTeX table, and vector PDF/PNG line plot with lambda on x-axis.

Usage:
  python scripts/run_lambda_sensitivity.py --train-seeds 0 20261 20262 --epochs 50
"""
import argparse
import csv
import json
import os
import random
import subprocess
import sys
import time
import numpy as np
import torch
torch.distributions.Distribution.set_default_validate_args(False)
from omegaconf import OmegaConf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "baseline")
TAB_DIR = os.path.join(REPO, "results", "tables")
FIG_DIR = os.path.join(REPO, "results", "figures")
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints", "lambda_sensitivity")

SEED0_L02_CKPT = os.path.join(REPO, "results", "checkpoints", "b2_dualgat_enhanced", "best_model.pkl")
P4_L02_ROOT = os.path.join(REPO, "results", "checkpoints", "b2_efa_vne")
WOCR_L00_SEED0_CKPT = os.path.join(REPO, "results", "checkpoints", "care_ablation", "wo_cr", "seed_0", "best_model.pkl")

for d in (OUT_DIR, TAB_DIR, FIG_DIR, CKPT_ROOT):
    os.makedirs(d, exist_ok=True)
sys.path.insert(0, REPO)

from hydra import compose, initialize_config_dir
from virne.utils.config import add_simulation_into_config, generate_run_id
from virne.system import DynamicSAGINSystem
from scripts.run_horizon_sensitivity import eval_with_lpr

LAMBDAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
TEST_SEEDS = [0, 1111, 2222, 3333, 4444]
VAL_SEED = 9999
GIT_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()

CONT_CONSTELLATIONS = {
    "iridium": (
        os.path.join(REPO, "datasets", "sagin", "continuous", "iridium", "sagin_geant_iridium.gml"),
        os.path.join(REPO, "datasets", "sagin", "continuous", "iridium", "snapshots"),
        114,
    ),
    "starlink": (
        os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "sagin_geant_starlink.gml"),
        os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "snapshots"),
        264,
    ),
}


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_lam_overrides(lam: float):
    use_cr = "true" if lam > 0.0 else "false"
    return [
        "solver.solver_name=ppo_dual_gat_enhanced",
        "st_hgt.use_ephemeris=true",
        "st_hgt.use_anchor_bias=true",
        f"st_hgt.use_handover_risk_reward={use_cr}",
        "st_hgt.risk_mode=linear",
        f"st_hgt.handover_risk_coef={lam}",
        "st_hgt.use_lifetime_aware_risk=false",
    ]


def load_cfg(overrides, const: str):
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[const]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.system.sagin_snapshots_dir = snap
    cfg.system.sagin_allow_wrap = False
    cfg.p_net_setting.topology.file_path = gml
    cfg.p_net_setting.topology.num_nodes = nnodes
    if cfg.experiment.run_id == "auto":
        cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)
    return cfg


def get_or_train_lambda_ckpt(lam: float, train_seed: int, num_epochs: int = 50,
                             train_vns: int = 1000, val_vns: int = 200, val_every: int = 5):
    # 1) Reuse default lambda = 0.2 verified checkpoints (all 3 seeds)
    if abs(lam - 0.2) < 1e-6:
        if train_seed == 0 and os.path.exists(SEED0_L02_CKPT):
            print(f"[REUSE lam=0.2] train_seed=0 -> {SEED0_L02_CKPT}", flush=True)
            return SEED0_L02_CKPT
        p4_ckpt = os.path.join(P4_L02_ROOT, f"seed_{train_seed}", "best_model.pkl")
        if os.path.exists(p4_ckpt):
            print(f"[REUSE lam=0.2] train_seed={train_seed} -> {p4_ckpt}", flush=True)
            return p4_ckpt

    # 2) Reuse lambda = 0.0 seed=0 from CARE w/o CR ablation
    if abs(lam - 0.0) < 1e-6 and train_seed == 0 and os.path.exists(WOCR_L00_SEED0_CKPT):
        print(f"[REUSE lam=0.0 w/o CR] train_seed=0 -> {WOCR_L00_SEED0_CKPT}", flush=True)
        return WOCR_L00_SEED0_CKPT

    l_key = f"lam_{str(lam).replace('.', 'p')}"
    ckpt_dir = os.path.join(CKPT_ROOT, l_key, f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        if json.load(open(meta_path)).get("status") == "completed":
            print(f"[SKIP] lam={lam} train_seed={train_seed} already completed.", flush=True)
            return best_ckpt

    set_all_seeds(train_seed)
    lam_ov = make_lam_overrides(lam)
    tr_ov = [
        f"experiment.seed={train_seed}",
        f"experiment.save_root_dir=lambda_tmp/{l_key}_s{train_seed}_tr",
        f"v_sim_setting.num_v_nets={train_vns}",
        f"training.num_train_epochs={num_epochs}",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + lam_ov
    system = DynamicSAGINSystem.from_config(load_cfg(tr_ov, "iridium"))
    solver, env = system.solver, system.env

    val_ov = [
        f"experiment.seed={VAL_SEED}",
        f"experiment.save_root_dir=lambda_tmp/{l_key}_s{train_seed}_val",
        f"v_sim_setting.num_v_nets={val_vns}",
        "training.num_train_epochs=0",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + lam_ov
    val_env = DynamicSAGINSystem.from_config(load_cfg(val_ov, "iridium")).env

    cum_updates = 0
    orig_upd = solver.update_grad
    def tracked_upd(loss):
        nonlocal cum_updates
        r = orig_upd(loss)
        cum_updates += 1
        return r
    solver.update_grad = tracked_upd
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)

    print(f"\n=== TRAIN CARE | lambda={lam} | train_seed={train_seed} | {train_vns} VNs x {num_epochs} Ep ===", flush=True)
    best_val = -1e9
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, num_epochs + 1):
        solver.train()
        solver.training_epoch_id = ep - 1
        ep_seed = train_seed if train_seed == 0 else (train_seed * 1000 + ep)
        inst = env.reset(seed=ep_seed)
        did_upd = False
        while True:
            sol, ibuf, last_v = solver.learn_with_instance(inst)
            solver.merge_instance_experience(inst, sol, ibuf, last_v)
            if solver.buffer.size() >= solver.target_steps:
                u_steps = solver.get_update_steps(ibuf) if hasattr(solver, "get_update_steps") else 1
                for _ in range(u_steps):
                    solver.update()
                    did_upd = True
            inst, _, done, _ = env.step(sol)
            if done:
                break
        if did_upd:
            scheduler.step()

        if ep % val_every == 0 or ep == num_epochs:
            vm = eval_with_lpr(solver, val_env, f"lam={lam}", 10.0, "iridium", val_vns, VAL_SEED, train_seed, best_ckpt)
            val_score = (vm["scr"] / 100.0) + 0.3 * vm["lrc"]
            is_best = val_score >= best_val
            if is_best:
                best_val = val_score
                best_ep = ep
                torch.save({"policy": solver.policy.state_dict(), "epoch": ep, "val_score": val_score}, best_ckpt)
            print(
                f"  [lam={lam:4.2f} s={train_seed} Ep {ep:02d}/{num_epochs}] upd={cum_updates} | "
                f"VAL SCR={vm['scr']:5.2f}% LRC={vm['lrc']:.3f} AffSvc={vm['affected_services']:3d} Cost={vm['recovery_cost']:6.1f} "
                f"score={val_score:.4f}{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    with open(meta_path, "w") as f:
        json.dump({
            "lambda": lam, "train_seed": train_seed, "status": "completed",
            "best_epoch": best_ep, "best_val_score": round(best_val, 6),
            "total_ppo_updates": cum_updates, "train_wall_min": train_min, "best_ckpt": best_ckpt,
        }, f, indent=2)
    return best_ckpt


def plot_and_summarize(rows, train_seeds):
    summary = []
    for lam in LAMBDAS:
        per_ts = []
        for ts in train_seeds:
            sub = [r for r in rows if abs(float(r["lambda"]) - lam) < 1e-6 and int(r["train_seed"]) == ts]
            if sub:
                per_ts.append({
                    "train_seed": ts,
                    "scr": float(np.mean([float(x["scr"]) for x in sub])),
                    "scr_test_std": float(np.std([float(x["scr"]) for x in sub])),
                    "lrc": float(np.mean([float(x["lrc"]) for x in sub])),
                    "aff_svc": float(np.mean([float(x["affected_services"]) for x in sub])),
                    "aff_evt": float(np.mean([float(x["affected_events"]) for x in sub])),
                    "cost": float(np.mean([float(x["recovery_cost"]) for x in sub])),
                    "lpr": float(np.mean([float(x["link_persistence_ratio"]) * 100.0 for x in sub])),
                })
        if not per_ts:
            continue
        n_ts = len(per_ts)
        summary.append({
            "lambda": lam,
            "n_train_seeds": n_ts,
            "scr_mean": round(float(np.mean([p["scr"] for p in per_ts])), 2),
            "scr_std": round(float(np.std([p["scr"] for p in per_ts])) if n_ts > 1 else per_ts[0]["scr_test_std"], 2),
            "lrc_mean": round(float(np.mean([p["lrc"] for p in per_ts])), 4),
            "lrc_std": round(float(np.std([p["lrc"] for p in per_ts])), 4),
            "aff_svc_mean": round(float(np.mean([p["aff_svc"] for p in per_ts])), 1),
            "aff_svc_std": round(float(np.std([p["aff_svc"] for p in per_ts])), 1),
            "aff_evt_mean": round(float(np.mean([p["aff_evt"] for p in per_ts])), 1),
            "cost_mean": round(float(np.mean([p["cost"] for p in per_ts])), 1),
            "cost_std": round(float(np.std([p["cost"] for p in per_ts])), 1),
            "lpr_mean": round(float(np.mean([p["lpr"] for p in per_ts])), 2),
            "lpr_std": round(float(np.std([p["lpr"] for p in per_ts])), 2),
            "per_train_seed": per_ts,
        })

    with open(os.path.join(OUT_DIR, "lambda_sensitivity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Impact of Connectivity Penalty Weight $\lambda$ on Starlink-264 ($\eta=0.08$, 3 Independent Train Seeds $\times$ 5 Matched Test Seeds, Default $\lambda=0.2$).}",
        r"\label{tab:lambda_sensitivity}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Penalty $\lambda$ & SCR (\%) & LRC & Affected Services & Affected Events & Recovery Cost & LPR (\%) \\",
        r"\midrule",
    ]
    for s in summary:
        lbl = f"$\\lambda = {s['lambda']:g}$" + (" (Default)" if abs(s["lambda"] - 0.2) < 1e-6 else "")
        tex.append(
            f"{lbl} & {s['scr_mean']:.2f} $\\pm$ {s['scr_std']:.2f} & "
            f"{s['lrc_mean']:.4f} $\\pm$ {s['lrc_std']:.4f} & "
            f"{s['aff_svc_mean']:.1f} $\\pm$ {s['aff_svc_std']:.1f} & "
            f"{s['aff_evt_mean']:.1f} & "
            f"{s['cost_mean']:.1f} $\\pm$ {s['cost_std']:.1f} & "
            f"{s['lpr_mean']:.2f} $\\pm$ {s['lpr_std']:.2f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(TAB_DIR, "table_lambda_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")

    if len(summary) >= 2:
        plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})
        xs = [s["lambda"] for s in summary]
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8))

        ax = axes[0, 0]
        ax.errorbar(xs, [s["scr_mean"] for s in summary], yerr=[s["scr_std"] for s in summary],
                    marker="o", color="#1b9e77", lw=1.8, capsize=3)
        ax.axvline(0.2, color="gray", ls=":", lw=1.0)
        ax.set_ylabel("Service Completion Rate (%)", color="#1b9e77")
        ax.set_xticks(xs)
        ax.set_title("(a) SCR & LRC vs. Connectivity Penalty $\\lambda$")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax2 = ax.twinx()
        ax2.errorbar(xs, [s["lrc_mean"] for s in summary], yerr=[s["lrc_std"] for s in summary],
                     marker="s", ls="--", color="#d95f02", lw=1.6, capsize=3)
        ax2.set_ylabel("Long-Term R/C Ratio (LRC)", color="#d95f02")

        ax = axes[0, 1]
        ax.errorbar(xs, [s["cost_mean"] / 1000.0 for s in summary], yerr=[s["cost_std"] / 1000.0 for s in summary],
                    marker="D", color="#7570b3", lw=1.8, capsize=3)
        ax.axvline(0.2, color="gray", ls=":", lw=1.0, label="Default $\\lambda=0.2$")
        ax.set_ylabel("Recovery Cost ($\\times 10^3$)")
        ax.set_xticks(xs)
        ax.set_title("(b) Recovery Cost vs. $\\lambda$")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

        ax = axes[1, 0]
        ax.errorbar(xs, [s["aff_svc_mean"] for s in summary], yerr=[s["aff_svc_std"] for s in summary],
                    marker="^", color="#e7298a", lw=1.8, capsize=3)
        ax.axvline(0.2, color="gray", ls=":", lw=1.0)
        ax.set_xlabel("Connectivity Penalty Weight $\\lambda$")
        ax.set_ylabel("Unique Affected Services")
        ax.set_xticks(xs)
        ax.set_title("(c) Affected Services vs. $\\lambda$")
        ax.grid(True, linestyle="--", alpha=0.4)

        ax = axes[1, 1]
        ax.errorbar(xs, [s["lpr_mean"] for s in summary], yerr=[s["lpr_std"] for s in summary],
                    marker="v", color="#386cb0", lw=1.8, capsize=3)
        ax.axvline(0.2, color="gray", ls=":", lw=1.0)
        ax.set_xlabel("Connectivity Penalty Weight $\\lambda$")
        ax.set_ylabel("Link Persistence Ratio (%)")
        ax.set_xticks(xs)
        ax.set_title("(d) Link Persistence Ratio vs. $\\lambda$")
        ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"fig_lambda_sensitivity.{ext}"))
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 20261, 20262])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    raw_csv = os.path.join(OUT_DIR, "lambda_sensitivity_raw.csv")
    rows, done_keys = [], set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((round(float(r["lambda"]), 4), int(r["train_seed"]), int(r["test_seed"])))

    # Pre-populate lambda=0.2 rows directly from verified horizon_sensitivity_raw.csv (1.0H0) if missing!
    h_csv = os.path.join(OUT_DIR, "horizon_sensitivity_raw.csv")
    if os.path.exists(h_csv):
        added = 0
        for r in csv.DictReader(open(h_csv, newline="")):
            if r["horizon_label"] == "1.0H0":
                ts, s = int(r["train_seed"]), int(r["test_seed"])
                if (0.2, ts, s) not in done_keys:
                    r2 = dict(r)
                    r2["lambda"] = 0.2
                    rows.append(r2)
                    done_keys.add((0.2, ts, s))
                    added += 1
        if added > 0:
            with open(raw_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print(f"[REUSE] Imported {added} verified lambda=0.2 Starlink rows from horizon_sensitivity_raw.csv", flush=True)

    # Seed-outer loop so complete 6-point curve is ready right after seed=0, then 20261 & 20262!
    for tseed in args.train_seeds:
        for lam in LAMBDAS:
            ckpt = get_or_train_lambda_ckpt(lam, tseed, num_epochs=args.epochs)
            needed = [s for s in TEST_SEEDS if (round(lam, 4), tseed, s) not in done_keys]
            if needed:
                ev_ov = [
                    "experiment.seed=0",
                    f"experiment.save_root_dir=lambda_tmp/eval_lam{str(lam).replace('.', 'p')}_ts{tseed}",
                    "v_sim_setting.num_v_nets=1000",
                    "training.num_train_epochs=0",
                    "training.use_cuda=true",
                    "system.sagin_recovery_policy=migrate",
                    "logger.backends=[]",
                    "recorder.if_save_records=false",
                    "recorder.if_temp_save_records=false",
                ] + make_lam_overrides(lam)
                sys_st = DynamicSAGINSystem.from_config(load_cfg(ev_ov, "starlink"))
                sd = torch.load(ckpt, map_location=sys_st.solver.device, weights_only=False)
                state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
                sys_st.solver.policy.load_state_dict(state)
                for s in needed:
                    r = eval_with_lpr(sys_st.solver, sys_st.env, f"lam={lam}", 10.0, "starlink", 1000, s, tseed, ckpt)
                    r["lambda"] = lam
                    rows.append(r)
                    done_keys.add((round(lam, 4), tseed, s))
                    with open(raw_csv, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(r.keys()))
                        w.writeheader()
                        w.writerows(rows)
            sub = [x for x in rows if abs(float(x["lambda"]) - lam) < 1e-6 and int(x["train_seed"]) == tseed]
            print(
                f"  [STARLINK lam={lam:4.2f} ts={tseed:5d}] "
                f"SCR={np.mean([float(x['scr']) for x in sub]):.2f}% "
                f"LRC={np.mean([float(x['lrc']) for x in sub]):.3f} "
                f"AffSvc={np.mean([float(x['affected_services']) for x in sub]):.1f} "
                f"AffEvt={np.mean([float(x['affected_events']) for x in sub]):.1f} "
                f"Cost={np.mean([float(x['recovery_cost']) for x in sub]):.1f} "
                f"LPR={np.mean([float(x['link_persistence_ratio'])*100 for x in sub]):.2f}%",
                flush=True,
            )
            plot_and_summarize(rows, args.train_seeds)

    print("\nCONNECTIVITY PENALTY LAMBDA SENSITIVITY STUDY COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
