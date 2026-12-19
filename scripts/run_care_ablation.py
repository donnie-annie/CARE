"""CARE single-component ablation study on continuous 350-slot SGP4:
  - CARE (Full):  reuses verified train_seed=0 checkpoint & results
  - CARE w/o CG:  removes RCT and predicted delay variation (delta_ltc) from physical graph
  - CARE w/o DP:  removes 4-D demand-aware path (Anchor) features from physical node obs
  - CARE w/o CR:  removes connectivity risk penalty from reward function
  - CARE w/o BF:  computes DP path features without bandwidth filtering (BW still enforced in routing)

All variants share identical architecture (302,082 params), training sequence (1000 VNs x 50 Ep),
Cosine LR (1e-3 -> 1e-4), independent validation (val_seed=9999, Survival + 0.3*LRC),
and 5 matched test seeds (0, 1111, 2222, 3333, 4444) across Iridium-114, OneWeb-176, Starlink-264
under both Migrate and Reroute-Only recovery.

Usage:
  python scripts/run_care_ablation.py --smoke
  python scripts/run_care_ablation.py --train-seeds 0 --epochs 50
"""
import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
import numpy as np
import torch
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "baseline")
TAB_DIR = os.path.join(REPO, "results", "tables")
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints", "care_ablation")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(CKPT_ROOT, exist_ok=True)
sys.path.insert(0, REPO)

from hydra import compose, initialize_config_dir
from virne.utils.config import add_simulation_into_config, generate_run_id
from virne.system import DynamicSAGINSystem

CONT_CONSTELLATIONS = {
    "iridium": (
        os.path.join(REPO, "datasets", "sagin", "continuous", "iridium", "sagin_geant_iridium.gml"),
        os.path.join(REPO, "datasets", "sagin", "continuous", "iridium", "snapshots"),
        114,
    ),
    "oneweb": (
        os.path.join(REPO, "datasets", "sagin", "continuous", "oneweb", "sagin_geant_oneweb.gml"),
        os.path.join(REPO, "datasets", "sagin", "continuous", "oneweb", "snapshots"),
        176,
    ),
    "starlink": (
        os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "sagin_geant_starlink.gml"),
        os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "snapshots"),
        264,
    ),
}

BASE_CARE_OVERRIDES = [
    "solver.solver_name=ppo_dual_gat_enhanced",
    "st_hgt.risk_mode=linear",
    "st_hgt.handover_risk_coef=0.20",
    "st_hgt.use_lifetime_aware_risk=false",
]

VARIANTS = {
    "wo_cg": {
        "name": "CARE w/o CG",
        "overrides": BASE_CARE_OVERRIDES + [
            "st_hgt.use_ephemeris=false",
            "st_hgt.use_anchor_bias=true",
            "st_hgt.use_handover_risk_reward=true",
            "+st_hgt.anchor_bw_filter=true",
        ],
    },
    "wo_dp": {
        "name": "CARE w/o DP",
        "overrides": BASE_CARE_OVERRIDES + [
            "st_hgt.use_ephemeris=true",
            "st_hgt.use_anchor_bias=false",
            "st_hgt.use_handover_risk_reward=true",
            "+st_hgt.anchor_bw_filter=true",
        ],
    },
    "wo_cr": {
        "name": "CARE w/o CR",
        "overrides": BASE_CARE_OVERRIDES + [
            "st_hgt.use_ephemeris=true",
            "st_hgt.use_anchor_bias=true",
            "st_hgt.use_handover_risk_reward=false",
            "+st_hgt.anchor_bw_filter=true",
        ],
    },
    "wo_bf": {
        "name": "CARE w/o BF",
        "overrides": BASE_CARE_OVERRIDES + [
            "st_hgt.use_ephemeris=true",
            "st_hgt.use_anchor_bias=true",
            "st_hgt.use_handover_risk_reward=true",
            "+st_hgt.anchor_bw_filter=false",
        ],
    },
}

GIT_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
TEST_SEEDS = [0, 1111, 2222, 3333, 4444]
VAL_SEED = 9999


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cont_cfg(overrides, constellation="iridium"):
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[constellation]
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


def eval_rich(solver, env, algo_name: str, const: str, policy: str, num_v_nets: int,
              test_seed: int, train_seed: int, ckpt_path: str):
    solver.eval()
    unique_aff = set()
    served_vn_sec = 0.0
    layer_util_acc = {0: 0.0, 1: 0.0, 2: 0.0}
    total_time_weight = 0.0
    prev_t = 0.0
    latencies_ms = []

    orig_handle = env._handle_affected_vn
    def spy_handle(v_net, record, aff_links):
        unique_aff.add(v_net.id)
        return orig_handle(v_net, record, aff_links)
    env._handle_affected_vn = spy_handle

    orig_release = env.release
    def spy_release():
        nonlocal served_vn_sec
        vid = env.v_net.id
        if vid in env.active_v_nets and vid not in env.dropped_v_nets:
            served_vn_sec += float(env.v_net.lifetime)
        return orig_release()
    env.release = spy_release

    orig_drop = env._drop_vn
    def spy_drop(v_net, record):
        nonlocal served_vn_sec
        served_vn_sec += max(0.0, float(env.curr_event["time"]) - float(v_net.arrival_time))
        return orig_drop(v_net, record)
    env._drop_vn = spy_drop

    try:
        t0 = time.perf_counter()
        instance = env.reset(seed=test_seed)
        while True:
            now_t = float(env.curr_event["time"])
            dt = max(0.0, now_t - prev_t)
            if dt > 0:
                for lyr in (0, 1, 2):
                    tot_c = sum(float(d["max_cpu"]) for _, d in env.p_net.nodes(data=True) if int(d.get("layer", 0)) == lyr)
                    rem_c = sum(float(d["cpu"]) for _, d in env.p_net.nodes(data=True) if int(d.get("layer", 0)) == lyr)
                    if tot_c > 0:
                        layer_util_acc[lyr] += dt * (1.0 - rem_c / tot_c)
                total_time_weight += dt
                prev_t = now_t
            ts = time.perf_counter()
            solution = solver.solve(instance)
            latencies_ms.append((time.perf_counter() - ts) * 1000.0)
            instance, _, done, _ = env.step(solution)
            if done:
                break
        eval_sec = time.perf_counter() - t0
    finally:
        env._handle_affected_vn = orig_handle
        env.release = orig_release
        env._drop_vn = orig_drop

    s = env.summary_records()
    n_arr = int(s.get("v_net_count", num_v_nets))
    n_acc = int(s.get("success_count", 0))
    n_drop = int(s.get("sagin_dropped_vns", 0))
    n_act = len(env.active_v_nets)
    n_comp = max(0, n_acc - n_drop)
    aff = int(s.get("sagin_affected_vns", 0))
    assert n_act == 0, f"Active leak: {algo_name} {const} {policy} s={test_seed}"
    return {
        "algorithm": algo_name,
        "git_commit": GIT_COMMIT[:10],
        "train_seed": train_seed,
        "validation_seed": VAL_SEED,
        "test_seed": test_seed,
        "constellation": const,
        "recovery_policy": policy,
        "num_requests": n_arr,
        "num_accepted": n_acc,
        "num_completed": n_comp,
        "num_dropped": n_drop,
        "num_active": n_act,
        "rac": round(n_acc / max(n_arr, 1), 6),
        "survival": round(n_comp / max(n_arr, 1), 6),
        "lrc": round(float(s.get("long_term_r2c_ratio", 0.0)), 6),
        "lar": round(float(s.get("long_term_avg_time_revenue", 0.0)), 6),
        "affected_events": aff,
        "unique_affected_services": len(unique_aff),
        "aff_per_1000_vn_hours": round(3.6e6 * aff / max(served_vn_sec, 1.0), 4),
        "reconfiguration_cost": round(float(s.get("sagin_migration_cost", 0.0)), 4),
        "ground_utilization": round(layer_util_acc[0] / max(total_time_weight, 1e-6), 6),
        "haps_utilization": round(layer_util_acc[1] / max(total_time_weight, 1e-6), 6),
        "leo_utilization": round(layer_util_acc[2] / max(total_time_weight, 1e-6), 6),
        "decision_latency_p50": round(float(np.percentile(latencies_ms, 50)), 4),
        "eval_runtime": round(eval_sec, 3),
        "checkpoint_path": ckpt_path,
    }


def train_variant(vkey: str, train_seed: int, num_epochs: int = 50,
                  train_vns: int = 1000, val_vns: int = 200, val_every: int = 5):
    spec = VARIANTS[vkey]
    ckpt_dir = os.path.join(CKPT_ROOT, vkey, f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        if json.load(open(meta_path)).get("status") == "completed":
            print(f"[SKIP] {spec['name']} train_seed={train_seed} already completed.", flush=True)
            return best_ckpt

    set_all_seeds(train_seed)
    tr_ov = [
        f"experiment.seed={train_seed}",
        f"experiment.save_root_dir=care_abl_tmp/{vkey}_s{train_seed}_tr",
        f"v_sim_setting.num_v_nets={train_vns}",
        f"training.num_train_epochs={num_epochs}",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + spec["overrides"]
    system = DynamicSAGINSystem.from_config(load_cont_cfg(tr_ov, "iridium"))
    solver, env = system.solver, system.env

    val_ov = [
        f"experiment.seed={VAL_SEED}",
        f"experiment.save_root_dir=care_abl_tmp/{vkey}_s{train_seed}_val",
        f"v_sim_setting.num_v_nets={val_vns}",
        "training.num_train_epochs=0",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + spec["overrides"]
    val_env = DynamicSAGINSystem.from_config(load_cont_cfg(val_ov, "iridium")).env

    cum_updates = 0
    orig_upd = solver.update_grad
    def tracked_upd(loss):
        nonlocal cum_updates
        r = orig_upd(loss)
        cum_updates += 1
        return r
    solver.update_grad = tracked_upd
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)

    print(f"\n=== TRAIN {spec['name']} | train_seed={train_seed} | {train_vns} VNs x {num_epochs} Ep ===", flush=True)
    best_val_score = -1e9
    best_epoch = 0
    t0 = time.perf_counter()

    for ep in range(1, num_epochs + 1):
        solver.train()
        solver.training_epoch_id = ep - 1
        ep_seed = train_seed if train_seed == 0 else (train_seed * 1000 + ep)
        instance = env.reset(seed=ep_seed)
        did_upd = False
        while True:
            solution, ibuf, last_v = solver.learn_with_instance(instance)
            solver.merge_instance_experience(instance, solution, ibuf, last_v)
            if solver.buffer.size() >= solver.target_steps:
                u_steps = solver.get_update_steps(ibuf) if hasattr(solver, "get_update_steps") else 1
                for _ in range(u_steps):
                    solver.update()
                    did_upd = True
            instance, _, done, _ = env.step(solution)
            if done:
                break
        if did_upd:
            scheduler.step()

        if ep % val_every == 0 or ep == num_epochs:
            vm = eval_rich(solver, val_env, spec["name"], "iridium", "migrate", val_vns, VAL_SEED, train_seed, best_ckpt)
            val_score = vm["survival"] + 0.3 * vm["lrc"]
            is_best = val_score >= best_val_score
            if is_best:
                best_val_score = val_score
                best_epoch = ep
                torch.save({"policy": solver.policy.state_dict(), "epoch": ep, "val_score": val_score}, best_ckpt)
            print(
                f"  [{spec['name']:12s} Ep {ep:02d}/{num_epochs}] upd={cum_updates} | "
                f"VAL Surv={vm['survival']*100:5.2f}% LRC={vm['lrc']:.3f} Aff={vm['affected_events']:3d} score={val_score:.4f}"
                f"{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    with open(meta_path, "w") as f:
        json.dump({
            "algorithm": spec["name"], "train_seed": train_seed, "status": "completed",
            "best_epoch": best_epoch, "best_val_score": round(best_val_score, 6),
            "total_ppo_updates": cum_updates, "train_wall_min": train_min, "best_ckpt": best_ckpt,
        }, f, indent=2)
    print(f"=== DONE {spec['name']} in {train_min:.1f}m | best_ep={best_epoch} best_val={best_val_score:.4f} ===", flush=True)
    return best_ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.smoke:
        print("=== CARE ABLATION SMOKE TEST (verify all 4 switches + active_end=0) ===", flush=True)
        for vkey, spec in VARIANTS.items():
            cfg = load_cont_cfg([
                "experiment.seed=0", f"experiment.save_root_dir=care_abl_tmp/smoke_{vkey}",
                "v_sim_setting.num_v_nets=20", "training.num_train_epochs=0", "training.use_cuda=true",
                "system.sagin_recovery_policy=migrate", "logger.backends=[]",
                "recorder.if_save_records=false", "recorder.if_temp_save_records=false",
            ] + spec["overrides"], "iridium")
            sys_v = DynamicSAGINSystem.from_config(cfg)
            inst = sys_v.env.reset(seed=0)
            from virne.solver.learning.reinforcement_learning.st_hgt_solver import STHGTInstanceEnv
            ie = STHGTInstanceEnv(inst["p_net"], inst["v_net"], sys_v.env.controller, sys_v.env.recorder, sys_v.env.counter, sys_v.env.logger, cfg)
            obs = ie.get_observation()
            if vkey == "wo_cg":
                assert float(np.abs(obs["p_net_x"][:, 7:9]).max()) == 0.0 and float(np.abs(obs["p_net_edge_rct"]).max()) == 0.0 and float(np.abs(obs["p_net_edge_delta_ltc"]).max()) == 0.0
            elif vkey == "wo_dp":
                assert float(np.abs(obs["anchor_feat"]).max()) == 0.0
            elif vkey == "wo_cr":
                assert ie.use_handover_risk_reward is False
            elif vkey == "wo_bf":
                assert ie.anchor_bw_filter is False
            r = eval_rich(sys_v.solver, sys_v.env, spec["name"], "iridium", "migrate", 20, 0, 0, "smoke")
            print(f"  SMOKE OK [{spec['name']:12s}]: switch verified | Surv={r['survival']*100:5.2f}% active_end={r['num_active']}", flush=True)
        print("CARE ABLATION SMOKE TEST PASSED!", flush=True)
        return

    raw_csv = os.path.join(OUT_DIR, "care_ablation_raw.csv")
    rows, done_keys = [], set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((r["algorithm"], int(r["train_seed"]), r["constellation"], r["recovery_policy"], int(r["test_seed"])))

    for vkey in ("wo_cg", "wo_dp", "wo_cr", "wo_bf"):
        spec = VARIANTS[vkey]
        for tseed in args.train_seeds:
            ckpt = train_variant(vkey, tseed, num_epochs=args.epochs)
            for pol in ("migrate", "reroute"):
                for const in ("iridium", "oneweb", "starlink"):
                    needed = [s for s in TEST_SEEDS if (spec["name"], tseed, const, pol, s) not in done_keys]
                    if not needed:
                        continue
                    ev_ov = [
                        "experiment.seed=0",
                        f"experiment.save_root_dir=care_abl_tmp/eval_{vkey}_ts{tseed}_{pol}_{const}",
                        "v_sim_setting.num_v_nets=1000",
                        "training.num_train_epochs=0",
                        "training.use_cuda=true",
                        f"system.sagin_recovery_policy={pol}",
                        "logger.backends=[]",
                        "recorder.if_save_records=false",
                        "recorder.if_temp_save_records=false",
                    ] + spec["overrides"]
                    system = DynamicSAGINSystem.from_config(load_cont_cfg(ev_ov, const))
                    sd = torch.load(ckpt, map_location=system.solver.device, weights_only=False)
                    system.solver.policy.load_state_dict(sd["policy"])
                    for s in needed:
                        r = eval_rich(system.solver, system.env, spec["name"], const, pol, 1000, s, tseed, ckpt)
                        rows.append(r)
                        done_keys.add((spec["name"], tseed, const, pol, s))
                        with open(raw_csv, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(r.keys()))
                            w.writeheader()
                            w.writerows(rows)
                    sub = [x for x in rows if x["algorithm"] == spec["name"] and int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                    print(
                        f"  [ABL {spec['name']:12s} ts={tseed} | {const:8s} | {pol:7s}] "
                        f"Surv={np.mean([float(x['survival'])*100 for x in sub]):.2f}+/-{np.std([float(x['survival'])*100 for x in sub]):.2f}% "
                        f"LRC={np.mean([float(x['lrc']) for x in sub]):.3f} Aff={np.mean([float(x['affected_events']) for x in sub]):.1f} "
                        f"Cost={np.mean([float(x['reconfiguration_cost']) for x in sub]):.1f}",
                        flush=True,
                    )

    # Also build summary JSON & LaTeX table combining CARE (Full, seed=0) + 4 ablations
    full_rows = []
    p4_csv = os.path.join(OUT_DIR, "phase4_multiseed_raw.csv")
    if os.path.exists(p4_csv):
        for r in csv.DictReader(open(p4_csv, newline="")):
            if r["algorithm"] == "EFA-VNE" and int(r["train_seed"]) == 0:
                r2 = dict(r)
                r2["algorithm"] = "CARE (Full)"
                full_rows.append(r2)
    all_abl = full_rows + rows
    summary = {}
    for aname in ("CARE (Full)", "CARE w/o CG", "CARE w/o DP", "CARE w/o CR", "CARE w/o BF"):
        summary[aname] = {}
        for pol in ("migrate", "reroute"):
            summary[aname][pol] = {}
            for const in ("iridium", "oneweb", "starlink"):
                sub = [x for x in all_abl if x["algorithm"] == aname and x["recovery_policy"] == pol and x["constellation"] == const]
                if sub:
                    summary[aname][pol][const] = {
                        "surv_mean": round(float(np.mean([float(x["survival"]) * 100 for x in sub])), 2),
                        "surv_std": round(float(np.std([float(x["survival"]) * 100 for x in sub])), 2),
                        "lrc_mean": round(float(np.mean([float(x["lrc"]) for x in sub])), 4),
                        "lar_mean": round(float(np.mean([float(x["lar"]) for x in sub])), 1),
                        "aff_mean": round(float(np.mean([float(x["affected_events"]) for x in sub])), 1),
                        "drop_mean": round(float(np.mean([float(x["num_dropped"]) for x in sub])), 2),
                        "cost_mean": round(float(np.mean([float(x["reconfiguration_cost"]) for x in sub])), 1),
                    }
    with open(os.path.join(OUT_DIR, "care_ablation_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nCARE ABLATION STUDY COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
