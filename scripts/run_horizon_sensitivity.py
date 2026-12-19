"""Prediction horizon sensitivity study for CARE on Starlink-264.

Configuration:
  - Default horizon H0 = 10 slots (600 s).
  - Tested horizons: H in {0.25*H0=2.5, 0.5*H0=5, H0=10, 1.5*H0=15, 2.0*H0=20} slots
    (150s, 300s, 600s, 900s, 1200s).
  - All 5 horizon snapshot sets share the EXACT SAME 350+20 continuous SGP4 orbital
    topologies (identical nodes, edges, BW, ltc, delta_ltc, actual topology changes);
    only edge `rct = min(future_alive_slots, H) / H` varies with H.
  - Reuses verified 3-seed H=10 checkpoints (train_seeds=[0, 20261, 20262]); trains
    H in {2.5, 5, 15, 20} independently from scratch across 3 seeds [0, 20261, 20262]
    on Iridium-114 (50 epochs x 1000 VNs, Cosine LR, independent val_seed=9999).
  - Evaluates all 15 models on Starlink-264 (eta=0.08, Migrate recovery, 5 matched test
    seeds [0, 1111, 2222, 3333, 4444]), reporting hierarchical mean +/- std across
    3 independent training seeds for:
      SCR (%), LRC, Affected Services, Recovery Cost, Link Persistence Ratio (LPR).
  - Outputs CSV, JSON, IEEE LaTeX table, and vector PDF/PNG line plots with H on x-axis.

Usage:
  python scripts/run_horizon_sensitivity.py --smoke
  python scripts/run_horizon_sensitivity.py --train-seeds 0 20261 20262 --epochs 50
"""
import argparse
import csv
import json
import math
import os
import random
import subprocess
import sys
import time
import networkx as nx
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
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints", "horizon_sensitivity")
HORIZON_DATA_ROOT = os.path.join(REPO, "datasets", "sagin", "continuous_horizon")
SEED0_H10_CKPT = os.path.join(REPO, "results", "checkpoints", "b2_dualgat_enhanced", "best_model.pkl")
P4_H10_ROOT = os.path.join(REPO, "results", "checkpoints", "b2_efa_vne")

for d in (OUT_DIR, TAB_DIR, FIG_DIR, CKPT_ROOT, HORIZON_DATA_ROOT):
    os.makedirs(d, exist_ok=True)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "datasets", "sagin"))

from hydra import compose, initialize_config_dir
from virne.utils.config import add_simulation_into_config, generate_run_id
from virne.system import DynamicSAGINSystem
import build_continuous_constellations as bcc

HORIZONS = [
    ("0.25H0", 2.5),
    ("0.5H0",  5.0),
    ("1.0H0", 10.0),
    ("1.5H0", 15.0),
    ("2.0H0", 20.0),
]

CARE_OVERRIDES = [
    "solver.solver_name=ppo_dual_gat_enhanced",
    "st_hgt.use_ephemeris=true",
    "st_hgt.use_anchor_bias=true",
    "st_hgt.use_handover_risk_reward=true",
    "st_hgt.risk_mode=linear",
    "st_hgt.handover_risk_coef=0.20",
    "st_hgt.use_lifetime_aware_risk=false",
]

CONST_PARAMS = {
    "iridium":  ("IRIDIUM",  6, 11,  780.0, 86.4, 180.0, False, 114),
    "starlink": ("STARLINK", 12, 18, 550.0, 53.0, 360.0, True,  264),
}

TEST_SEEDS = [0, 1111, 2222, 3333, 4444]
VAL_SEED = 9999
GIT_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_horizon_snapshots(const: str, h_label: str, h_slots: float):
    """
    Build 350 continuous SGP4 snapshots with exact lookahead horizon `h_slots`
    (using 350 + 20 raw SGP4 steps so all horizons up to H=20 have ZERO wrap-around).
    For H=10 (1.0H0), reuses the exact existing datasets/sagin/continuous/{const}/.
    """
    if abs(h_slots - 10.0) < 1e-6:
        gml = os.path.join(REPO, "datasets", "sagin", "continuous", const, f"sagin_geant_{const}.gml")
        snap = os.path.join(REPO, "datasets", "sagin", "continuous", const, "snapshots")
        return gml, snap

    tag = f"{const}_h{str(h_slots).replace('.', 'p')}"
    sub_dir = os.path.join(HORIZON_DATA_ROOT, tag)
    snap_dir = os.path.join(sub_dir, "snapshots")
    gml_path = os.path.join(sub_dir, f"sagin_geant_{tag}.gml")
    if os.path.exists(gml_path) and os.path.exists(os.path.join(snap_dir, "sagin_t349.gml")):
        return gml_path, snap_dir

    # First ensure base 370-slot raw snapshots exist (built with horizon=20 once per constellation)
    base_tag = f"{const}_base370"
    base_dir = os.path.join(HORIZON_DATA_ROOT, base_tag)
    base_snap_dir = os.path.join(base_dir, "snapshots")
    if not os.path.exists(os.path.join(base_snap_dir, "sagin_t369.gml")):
        prefix, n_planes, spp, alt, inc, raan, wrap_ip, _ = CONST_PARAMS[const]
        orig_root = bcc.CONT_ROOT
        try:
            bcc.CONT_ROOT = HORIZON_DATA_ROOT
            bcc.build_continuous_constellation(
                key=base_tag, prefix=prefix, num_planes=n_planes, sats_per_plane=spp,
                altitude_km=alt, inclination_deg=inc, raan_span_deg=raan,
                wrap_interplane=wrap_ip, num_sim_snapshots=370, horizon=1,
                step_seconds=60, min_elevation_deg=15.0, seed=0,
            )
        finally:
            bcc.CONT_ROOT = orig_root

    # Load all 370 raw graphs and re-annotate ONLY `rct` for horizon = h_slots
    raw_graphs = [nx.read_gml(os.path.join(base_snap_dir, f"sagin_t{t:03d}.gml"), label="id") for t in range(370)]
    os.makedirs(snap_dir, exist_ok=True)
    max_look = int(math.ceil(h_slots))
    for t_idx in range(350):
        G = raw_graphs[t_idx].copy()
        for u, v, data in G.edges(data=True):
            lt = data.get("link_type", "G2G")
            if lt in ("G2G", "A2G", "A2A", "ISL"):
                rct_val = 1.0
            else:
                alive = 0
                for step_ahead in range(1, max_look + 1):
                    if raw_graphs[t_idx + step_ahead].has_edge(u, v):
                        alive += 1
                    else:
                        break
                rct_val = min(float(alive), float(h_slots)) / float(h_slots)
            data["rct"] = round(rct_val, 3)
        nx.write_gml(G, os.path.join(snap_dir, f"sagin_t{t_idx:03d}.gml"))
        if t_idx == 0:
            nx.write_gml(G, gml_path)
    print(f"[SNAPSHOTS] Built {tag} (350 slots, H={h_slots} slots = {int(h_slots*60)}s)", flush=True)
    return gml_path, snap_dir


def load_h_cfg(overrides, const: str, gml: str, snap: str, h_slots: float):
    os.chdir(REPO)
    nnodes = CONST_PARAMS[const][-1]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.system.sagin_snapshots_dir = snap
    cfg.system.sagin_allow_wrap = False
    cfg.p_net_setting.topology.file_path = gml
    cfg.p_net_setting.topology.num_nodes = nnodes
    cfg.st_hgt.ephemeris_horizon_sec = float(h_slots * 60.0)
    if cfg.experiment.run_id == "auto":
        cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)
    return cfg


def eval_with_lpr(solver, env, h_label: str, h_slots: float, const: str, num_v_nets: int,
                  test_seed: int, train_seed: int, ckpt_path: str):
    """Evaluate frozen model and compute SCR, LRC, Affected Services, Recovery Cost, and Link Persistence Ratio (LPR)."""
    solver.eval()
    unique_aff = set()
    initial_links_by_vn = {}
    broken_links_by_vn = {}

    orig_handle = env._handle_affected_vn
    def spy_handle(v_net, record, aff_links):
        unique_aff.add(v_net.id)
        if v_net.id in broken_links_by_vn:
            for e in aff_links:
                e_norm = (min(e[0], e[1]), max(e[0], e[1]))
                if e_norm in initial_links_by_vn.get(v_net.id, set()):
                    broken_links_by_vn[v_net.id].add(e_norm)
        return orig_handle(v_net, record, aff_links)
    env._handle_affected_vn = spy_handle

    try:
        t0 = time.perf_counter()
        instance = env.reset(seed=test_seed)
        while True:
            solution = solver.solve(instance)
            v_id = instance["v_net"].id
            if solution.get("result", False):
                init_p_links = set()
                for p_links in solution.get("link_paths", {}).values():
                    for e in p_links:
                        init_p_links.add((min(e[0], e[1]), max(e[0], e[1])))
                initial_links_by_vn[v_id] = init_p_links
                broken_links_by_vn[v_id] = set()
            instance, _, done, _ = env.step(solution)
            if done:
                break
        eval_sec = time.perf_counter() - t0
    finally:
        env._handle_affected_vn = orig_handle

    s = env.summary_records()
    n_arr = int(s.get("v_net_count", num_v_nets))
    n_acc = int(s.get("success_count", 0))
    n_drop = int(s.get("sagin_dropped_vns", 0))
    n_act = len(env.active_v_nets)
    n_comp = max(0, n_acc - n_drop)
    assert n_act == 0, f"Active leak: H={h_label} ts={train_seed} s={test_seed}"

    # Link Persistence Ratio (LPR): fraction of initially mapped physical links that remained unbroken
    total_init_links = sum(len(v) for v in initial_links_by_vn.values())
    total_broken_init_links = sum(len(v) for v in broken_links_by_vn.values())
    lpr = (total_init_links - total_broken_init_links) / max(total_init_links, 1)

    return {
        "horizon_label": h_label,
        "horizon_slots": h_slots,
        "horizon_sec": int(h_slots * 60),
        "train_seed": train_seed,
        "test_seed": test_seed,
        "constellation": const,
        "num_requests": n_arr,
        "num_accepted": n_acc,
        "num_completed": n_comp,
        "num_dropped": n_drop,
        "scr": round(n_comp / max(n_arr, 1) * 100.0, 4),
        "lrc": round(float(s.get("long_term_r2c_ratio", 0.0)), 6),
        "lar": round(float(s.get("long_term_avg_time_revenue", 0.0)), 4),
        "affected_events": int(s.get("sagin_affected_vns", 0)),
        "affected_services": len(unique_aff),
        "recovery_cost": round(float(s.get("sagin_migration_cost", 0.0)), 4),
        "link_persistence_ratio": round(float(lpr), 6),
        "total_init_links": total_init_links,
        "broken_init_links": total_broken_init_links,
        "eval_runtime": round(eval_sec, 3),
        "checkpoint_path": ckpt_path,
        "git_commit": GIT_COMMIT[:10],
    }


def get_or_train_horizon_ckpt(h_label: str, h_slots: float, train_seed: int,
                              num_epochs: int = 50, train_vns: int = 1000,
                              val_vns: int = 200, val_every: int = 5):
    # Reuse verified H0 = 10 checkpoints directly!
    if abs(h_slots - 10.0) < 1e-6:
        if train_seed == 0 and os.path.exists(SEED0_H10_CKPT):
            print(f"[REUSE H0=10] train_seed=0 -> {SEED0_H10_CKPT}", flush=True)
            return SEED0_H10_CKPT
        p4_ckpt = os.path.join(P4_H10_ROOT, f"seed_{train_seed}", "best_model.pkl")
        if os.path.exists(p4_ckpt):
            print(f"[REUSE H0=10] train_seed={train_seed} -> {p4_ckpt}", flush=True)
            return p4_ckpt

    h_key = f"h_{str(h_slots).replace('.', 'p')}"
    ckpt_dir = os.path.join(CKPT_ROOT, h_key, f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        if json.load(open(meta_path)).get("status") == "completed":
            print(f"[SKIP] H={h_label} ({h_slots}) train_seed={train_seed} already completed.", flush=True)
            return best_ckpt

    gml_ir, snap_ir = ensure_horizon_snapshots("iridium", h_label, h_slots)
    set_all_seeds(train_seed)
    tr_ov = [
        f"experiment.seed={train_seed}",
        f"experiment.save_root_dir=horizon_tmp/{h_key}_s{train_seed}_tr",
        f"v_sim_setting.num_v_nets={train_vns}",
        f"training.num_train_epochs={num_epochs}",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + CARE_OVERRIDES
    system = DynamicSAGINSystem.from_config(load_h_cfg(tr_ov, "iridium", gml_ir, snap_ir, h_slots))
    solver, env = system.solver, system.env

    val_ov = [
        f"experiment.seed={VAL_SEED}",
        f"experiment.save_root_dir=horizon_tmp/{h_key}_s{train_seed}_val",
        f"v_sim_setting.num_v_nets={val_vns}",
        "training.num_train_epochs=0",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + CARE_OVERRIDES
    val_env = DynamicSAGINSystem.from_config(load_h_cfg(val_ov, "iridium", gml_ir, snap_ir, h_slots)).env

    cum_updates = 0
    orig_upd = solver.update_grad
    def tracked_upd(loss):
        nonlocal cum_updates
        r = orig_upd(loss)
        cum_updates += 1
        return r
    solver.update_grad = tracked_upd
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)

    print(f"\n=== TRAIN CARE | H={h_label} ({h_slots} slots) | train_seed={train_seed} | {train_vns} VNs x {num_epochs} Ep ===", flush=True)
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
            vm = eval_with_lpr(solver, val_env, h_label, h_slots, "iridium", val_vns, VAL_SEED, train_seed, best_ckpt)
            val_score = (vm["scr"] / 100.0) + 0.3 * vm["lrc"]
            is_best = val_score >= best_val
            if is_best:
                best_val = val_score
                best_ep = ep
                torch.save({"policy": solver.policy.state_dict(), "epoch": ep, "val_score": val_score}, best_ckpt)
            print(
                f"  [H={h_label:6s} s={train_seed} Ep {ep:02d}/{num_epochs}] upd={cum_updates} | "
                f"VAL SCR={vm['scr']:5.2f}% LRC={vm['lrc']:.3f} AffSvc={vm['affected_services']:3d} LPR={vm['link_persistence_ratio']:.3f} "
                f"score={val_score:.4f}{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    with open(meta_path, "w") as f:
        json.dump({
            "horizon_label": h_label, "horizon_slots": h_slots, "train_seed": train_seed,
            "status": "completed", "best_epoch": best_ep, "best_val_score": round(best_val, 6),
            "total_ppo_updates": cum_updates, "train_wall_min": train_min, "best_ckpt": best_ckpt,
        }, f, indent=2)
    return best_ckpt


def plot_and_summarize(rows, train_seeds):
    summary = []
    for h_label, h_slots in HORIZONS:
        per_ts = []
        for ts in train_seeds:
            sub = [r for r in rows if r["horizon_label"] == h_label and int(r["train_seed"]) == ts]
            if sub:
                per_ts.append({
                    "train_seed": ts,
                    "scr": float(np.mean([float(x["scr"]) for x in sub])),
                    "lrc": float(np.mean([float(x["lrc"]) for x in sub])),
                    "aff_svc": float(np.mean([float(x["affected_services"]) for x in sub])),
                    "aff_evt": float(np.mean([float(x["affected_events"]) for x in sub])),
                    "cost": float(np.mean([float(x["recovery_cost"]) for x in sub])),
                    "lpr": float(np.mean([float(x["link_persistence_ratio"]) * 100.0 for x in sub])),
                })
        if not per_ts:
            continue
        summary.append({
            "horizon_label": h_label,
            "horizon_slots": h_slots,
            "horizon_min": h_slots,
            "n_train_seeds": len(per_ts),
            "scr_mean": round(float(np.mean([p["scr"] for p in per_ts])), 2),
            "scr_std": round(float(np.std([p["scr"] for p in per_ts])), 2),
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

    with open(os.path.join(OUT_DIR, "horizon_sensitivity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # LaTeX Table
    tex = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Prediction Horizon Sensitivity of CARE on Starlink-264 ($\eta=0.08$, 3 Independent Train Seeds $\times$ 5 Matched Test Seeds, $H_0=10$ min).}",
        r"\label{tab:horizon_sensitivity}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Horizon $H$ & SCR (\%) & LRC & Affected Services & Affected Events & Recovery Cost & LPR (\%) \\",
        r"\midrule",
    ]
    for s in summary:
        lbl = f"${s['horizon_label'].replace('H0', 'H_0')}$ ({s['horizon_slots']:g} min)"
        tex.append(
            f"{lbl} & {s['scr_mean']:.2f} $\\pm$ {s['scr_std']:.2f} & "
            f"{s['lrc_mean']:.4f} $\\pm$ {s['lrc_std']:.4f} & "
            f"{s['aff_svc_mean']:.1f} $\\pm$ {s['aff_svc_std']:.1f} & "
            f"{s['aff_evt_mean']:.1f} & "
            f"{s['cost_mean']:.1f} $\\pm$ {s['cost_std']:.1f} & "
            f"{s['lpr_mean']:.2f} $\\pm$ {s['lpr_std']:.2f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    with open(os.path.join(TAB_DIR, "table_horizon_sensitivity.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(tex) + "\n")

    # Line Plot with H on x-axis
    if len(summary) >= 2:
        plt.rcParams.update({"font.family": "serif", "font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})
        xs = [s["horizon_slots"] for s in summary]
        xlabels = [f"{s['horizon_label']}\n({s['horizon_slots']:g}m)" for s in summary]
        fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8))

        # (a) SCR & LRC (twin axis)
        ax = axes[0, 0]
        ax.errorbar(xs, [s["scr_mean"] for s in summary], yerr=[s["scr_std"] for s in summary],
                    marker="o", color="#1b9e77", lw=1.8, capsize=3, label="SCR (%)")
        ax.set_ylabel("Service Completion Rate (%)", color="#1b9e77")
        ax.set_xticks(xs); ax.set_xticklabels(xlabels)
        ax.set_title("(a) SCR & LRC vs. Prediction Horizon $H$")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax2 = ax.twinx()
        ax2.errorbar(xs, [s["lrc_mean"] for s in summary], yerr=[s["lrc_std"] for s in summary],
                     marker="s", ls="--", color="#d95f02", lw=1.6, capsize=3, label="LRC")
        ax2.set_ylabel("Long-Term R/C Ratio (LRC)", color="#d95f02")

        # (b) Recovery Cost
        ax = axes[0, 1]
        ax.errorbar(xs, [s["cost_mean"] / 1000.0 for s in summary], yerr=[s["cost_std"] / 1000.0 for s in summary],
                    marker="D", color="#7570b3", lw=1.8, capsize=3)
        ax.axvline(10.0, color="gray", ls=":", lw=1.0, label="Default $H_0$")
        ax.set_ylabel("Recovery Cost ($\\times 10^3$)")
        ax.set_xticks(xs); ax.set_xticklabels(xlabels)
        ax.set_title("(b) Recovery Cost vs. Prediction Horizon $H$")
        ax.legend(frameon=False, fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.4)

        # (c) Affected Services
        ax = axes[1, 0]
        ax.errorbar(xs, [s["aff_svc_mean"] for s in summary], yerr=[s["aff_svc_std"] for s in summary],
                    marker="^", color="#e7298a", lw=1.8, capsize=3)
        ax.set_xlabel("Prediction Horizon $H$")
        ax.set_ylabel("Unique Affected Services")
        ax.set_xticks(xs); ax.set_xticklabels(xlabels)
        ax.set_title("(c) Affected Services vs. Prediction Horizon $H$")
        ax.grid(True, linestyle="--", alpha=0.4)

        # (d) Link Persistence Ratio (LPR)
        ax = axes[1, 1]
        ax.errorbar(xs, [s["lpr_mean"] for s in summary], yerr=[s["lpr_std"] for s in summary],
                    marker="v", color="#386cb0", lw=1.8, capsize=3)
        ax.set_xlabel("Prediction Horizon $H$")
        ax.set_ylabel("Link Persistence Ratio (%)")
        ax.set_xticks(xs); ax.set_xticklabels(xlabels)
        ax.set_title("(d) Link Persistence Ratio vs. Prediction Horizon $H$")
        ax.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(FIG_DIR, f"fig_horizon_sensitivity.{ext}"))
        plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 20261, 20262])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.smoke:
        print("=== HORIZON SENSITIVITY SMOKE TEST ===", flush=True)
        for h_label, h_slots in HORIZONS:
            gml_st, snap_st = ensure_horizon_snapshots("starlink", h_label, h_slots)
            cfg = load_h_cfg([
                "experiment.seed=0", f"experiment.save_root_dir=horizon_tmp/smoke_{h_label}",
                "v_sim_setting.num_v_nets=30", "training.num_train_epochs=0", "training.use_cuda=true",
                "system.sagin_recovery_policy=migrate", "logger.backends=[]",
                "recorder.if_save_records=false", "recorder.if_temp_save_records=false",
            ] + CARE_OVERRIDES, "starlink", gml_st, snap_st, h_slots)
            sys_s = DynamicSAGINSystem.from_config(cfg)
            sd = torch.load(SEED0_H10_CKPT, map_location=sys_s.solver.device, weights_only=False)
            sys_s.solver.policy.load_state_dict(sd["policy"])
            r = eval_with_lpr(sys_s.solver, sys_s.env, h_label, h_slots, "starlink", 30, 0, 0, SEED0_H10_CKPT)
            print(f"  SMOKE OK [H={h_label:6s} ({h_slots:4.1f}m)]: SCR={r['scr']:5.2f}% LRC={r['lrc']:.3f} AffSvc={r['affected_services']:2d} Cost={r['recovery_cost']:6.1f} LPR={r['link_persistence_ratio']*100:5.2f}%", flush=True)
        print("HORIZON SENSITIVITY SMOKE TEST PASSED!", flush=True)
        return

    raw_csv = os.path.join(OUT_DIR, "horizon_sensitivity_raw.csv")
    rows, done_keys = [], set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((r["horizon_label"], int(r["train_seed"]), int(r["test_seed"])))

    # Order: H=1.0H0 (reused instant eval) -> 0.25H0 -> 0.5H0 -> 1.5H0 -> 2.0H0
    ordered_h = [("1.0H0", 10.0), ("0.25H0", 2.5), ("0.5H0", 5.0), ("1.5H0", 15.0), ("2.0H0", 20.0)]
    for h_label, h_slots in ordered_h:
        gml_st, snap_st = ensure_horizon_snapshots("starlink", h_label, h_slots)
        for tseed in args.train_seeds:
            ckpt = get_or_train_horizon_ckpt(h_label, h_slots, tseed, num_epochs=args.epochs)
            needed = [s for s in TEST_SEEDS if (h_label, tseed, s) not in done_keys]
            if needed:
                ev_ov = [
                    "experiment.seed=0",
                    f"experiment.save_root_dir=horizon_tmp/eval_{h_label}_ts{tseed}",
                    "v_sim_setting.num_v_nets=1000",
                    "training.num_train_epochs=0",
                    "training.use_cuda=true",
                    "system.sagin_recovery_policy=migrate",
                    "logger.backends=[]",
                    "recorder.if_save_records=false",
                    "recorder.if_temp_save_records=false",
                ] + CARE_OVERRIDES
                sys_st = DynamicSAGINSystem.from_config(load_h_cfg(ev_ov, "starlink", gml_st, snap_st, h_slots))
                sd = torch.load(ckpt, map_location=sys_st.solver.device, weights_only=False)
                state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
                sys_st.solver.policy.load_state_dict(state)
                for s in needed:
                    r = eval_with_lpr(sys_st.solver, sys_st.env, h_label, h_slots, "starlink", 1000, s, tseed, ckpt)
                    rows.append(r)
                    done_keys.add((h_label, tseed, s))
                    with open(raw_csv, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(r.keys()))
                        w.writeheader()
                        w.writerows(rows)
            sub = [x for x in rows if x["horizon_label"] == h_label and int(x["train_seed"]) == tseed]
            print(
                f"  [STARLINK H={h_label:6s} ts={tseed:5d}] "
                f"SCR={np.mean([float(x['scr']) for x in sub]):.2f}% "
                f"LRC={np.mean([float(x['lrc']) for x in sub]):.3f} "
                f"AffSvc={np.mean([float(x['affected_services']) for x in sub]):.1f} "
                f"Cost={np.mean([float(x['recovery_cost']) for x in sub]):.1f} "
                f"LPR={np.mean([float(x['link_persistence_ratio'])*100 for x in sub]):.2f}%",
                flush=True,
            )
        # Update intermediate summary & plot after every completed horizon
        plot_and_summarize(rows, args.train_seeds)

    print("\nPREDICTION HORIZON SENSITIVITY STUDY COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
