"""Multi-seed training and evaluation for PPO-DualGAT-Matched and CARE
on continuous 350-slot SGP4 across Iridium-114, OneWeb-176, and Starlink-264.

Usage:
  python scripts/run_phase4_multiseed.py --models b2 b1 --train-seeds 0 20261 20262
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
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints")
SEED0_ROOT = os.path.join(REPO, "results", "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)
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

MODEL_SPECS = {
    "b1": {
        "name": "PPO-DualGAT-Matched",
        "tag": "b1_dualgat_matched",
        "seed0_ckpt": os.path.join(SEED0_ROOT, "b1_dualgat_matched", "best_model.pkl"),
        "overrides": ["solver.solver_name=ppo_dual_gat+"],
    },
    "b2": {
        "name": "EFA-VNE",
        "tag": "b2_efa_vne",
        "seed0_ckpt": os.path.join(SEED0_ROOT, "b2_dualgat_enhanced", "best_model.pkl"),
        "overrides": [
            "solver.solver_name=ppo_dual_gat_enhanced",
            "st_hgt.use_handover_risk_reward=true",
            "st_hgt.risk_mode=linear",
            "st_hgt.handover_risk_coef=0.20",
            "st_hgt.use_lifetime_aware_risk=false",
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
        curr_t = float(env.curr_event["time"])
        served_vn_sec += max(0.0, curr_t - float(v_net.arrival_time))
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
    rac = n_acc / max(n_arr, 1)
    surv = n_comp / max(n_arr, 1)
    lrc = float(s.get("long_term_r2c_ratio", 0.0))
    lar = float(s.get("long_term_avg_time_revenue", 0.0))
    aff = int(s.get("sagin_affected_vns", 0))
    rer_cnt = int(s.get("sagin_reroute_success", 0))
    mig_cnt = int(s.get("sagin_migration_success", 0))
    cost = float(s.get("sagin_migration_cost", 0.0))
    cfg_hash = hashlib.md5(f"{algo_name}_ts{train_seed}".encode()).hexdigest()[:10]

    return {
        "algorithm": algo_name,
        "algorithm_version": "v1.0",
        "git_commit": GIT_COMMIT[:10],
        "train_seed": train_seed,
        "validation_seed": VAL_SEED,
        "test_seed": test_seed,
        "constellation": const,
        "orbital_epoch": "2026-01-01T00:00Z",
        "arrival_rate": 0.08,
        "recovery_policy": policy,
        "workload_type": "general_vn",
        "num_requests": n_arr,
        "num_accepted": n_acc,
        "num_completed": n_comp,
        "num_dropped": n_drop,
        "num_active": n_act,
        "rac": round(rac, 6),
        "survival": round(surv, 6),
        "lrc": round(lrc, 6),
        "lar": round(lar, 6),
        "affected_events": aff,
        "unique_affected_services": len(unique_aff),
        "aff_per_1000_vn_hours": round(3.6e6 * aff / max(served_vn_sec, 1.0), 4),
        "reroute_count": rer_cnt,
        "migration_count": mig_cnt,
        "reconfiguration_cost": round(cost, 4),
        "served_vn_seconds": round(served_vn_sec, 2),
        "ground_utilization": round(layer_util_acc[0] / max(total_time_weight, 1e-6), 6),
        "haps_utilization": round(layer_util_acc[1] / max(total_time_weight, 1e-6), 6),
        "leo_utilization": round(layer_util_acc[2] / max(total_time_weight, 1e-6), 6),
        "decision_latency_mean": round(float(np.mean(latencies_ms)), 4),
        "decision_latency_p50": round(float(np.percentile(latencies_ms, 50)), 4),
        "decision_latency_p95": round(float(np.percentile(latencies_ms, 95)), 4),
        "decision_latency_p99": round(float(np.percentile(latencies_ms, 99)), 4),
        "eval_runtime": round(eval_sec, 3),
        "checkpoint_path": ckpt_path,
        "config_hash": cfg_hash,
    }


def train_model_seed(model_key: str, train_seed: int, num_epochs: int = 50,
                     train_vns: int = 1000, val_vns: int = 200, val_every: int = 5):
    spec = MODEL_SPECS[model_key]
    if train_seed == 0 and os.path.exists(spec["seed0_ckpt"]):
        print(f"[REUSE] {spec['name']} train_seed=0 verified checkpoint: {spec['seed0_ckpt']}", flush=True)
        return spec["seed0_ckpt"]

    ckpt_dir = os.path.join(CKPT_ROOT, spec["tag"], f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        meta = json.load(open(meta_path))
        if meta.get("status") == "completed":
            print(f"[SKIP] {spec['name']} train_seed={train_seed} already completed ({best_ckpt}).", flush=True)
            return best_ckpt

    set_all_seeds(train_seed)
    tr_overrides = [
        f"experiment.seed={train_seed}",
        f"experiment.save_root_dir=phase4_tmp/{spec['tag']}_s{train_seed}_train",
        f"v_sim_setting.num_v_nets={train_vns}",
        f"training.num_train_epochs={num_epochs}",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + spec["overrides"]
    cfg = load_cont_cfg(tr_overrides, constellation="iridium")
    system = DynamicSAGINSystem.from_config(cfg)
    solver, env = system.solver, system.env

    val_overrides = [
        f"experiment.seed={VAL_SEED}",
        f"experiment.save_root_dir=phase4_tmp/{spec['tag']}_s{train_seed}_val",
        f"v_sim_setting.num_v_nets={val_vns}",
        "training.num_train_epochs=0",
        "training.use_cuda=true",
        "system.sagin_recovery_policy=migrate",
        "logger.backends=[]",
        "recorder.if_save_records=false",
        "recorder.if_temp_save_records=false",
    ] + spec["overrides"]
    val_env = DynamicSAGINSystem.from_config(load_cont_cfg(val_overrides, constellation="iridium")).env

    cum_updates = 0
    total_env_steps = 0
    orig_upd = solver.update_grad
    def tracked_upd(loss):
        nonlocal cum_updates
        r = orig_upd(loss)
        cum_updates += 1
        return r
    solver.update_grad = tracked_upd
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)
    n_params = sum(p.numel() for p in solver.policy.parameters())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"\n=== TRAIN {spec['name']} | train_seed={train_seed} | {train_vns} VNs x {num_epochs} Ep | params={n_params:,} ===", flush=True)
    best_val_score = -1e9
    best_epoch = 0
    val_history = []
    t0 = time.perf_counter()

    for ep in range(1, num_epochs + 1):
        solver.train()
        solver.training_epoch_id = ep - 1
        ep_seed = train_seed * 1000 + ep
        instance = env.reset(seed=ep_seed)
        did_upd = False
        while True:
            solution, instance_buffer, last_value = solver.learn_with_instance(instance)
            total_env_steps += instance_buffer.size()
            solver.merge_instance_experience(instance, solution, instance_buffer, last_value)
            if solver.buffer.size() >= solver.target_steps:
                u_steps = solver.get_update_steps(instance_buffer) if hasattr(solver, "get_update_steps") else 1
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
                torch.save({"policy": solver.policy.state_dict(), "epoch": ep, "train_seed": train_seed, "val_score": val_score}, best_ckpt)
            val_history.append({"epoch": ep, "val_surv": vm["survival"], "val_lrc": vm["lrc"], "val_score": val_score, "updates": cum_updates})
            print(
                f"  Ep {ep:02d}/{num_epochs} | lr={solver.optimizer.param_groups[0]['lr']:.5f} upd={cum_updates} | "
                f"VAL Surv={vm['survival']*100:5.2f}% LRC={vm['lrc']:.3f} Aff={vm['affected_events']:3d} score={val_score:.4f}"
                f"{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    meta = {
        "algorithm": spec["name"],
        "train_seed": train_seed,
        "status": "completed",
        "num_epochs": num_epochs,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_score": round(best_val_score, 6),
        "total_ppo_updates": cum_updates,
        "total_env_steps": total_env_steps,
        "train_wall_min": train_min,
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "best_ckpt": best_ckpt,
        "git_commit": GIT_COMMIT,
        "val_history": val_history,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== DONE {spec['name']} train_seed={train_seed} in {train_min:.1f}m | best_ep={best_epoch} best_val={best_val_score:.4f} ===", flush=True)
    return best_ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["b2", "b1"], choices=["b1", "b2"])
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 20261, 20262])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    raw_csv = os.path.join(OUT_DIR, "phase4_multiseed_raw.csv")
    rows = []
    done_keys = set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((r["algorithm"], int(r["train_seed"]), r["constellation"], r["recovery_policy"], int(r["test_seed"])))

    for mkey in args.models:
        spec = MODEL_SPECS[mkey]
        for tseed in args.train_seeds:
            ckpt = train_model_seed(mkey, tseed, num_epochs=args.epochs)
            for pol in ("migrate", "reroute"):
                for const in ("iridium", "oneweb", "starlink"):
                    needed = [s for s in TEST_SEEDS if (spec["name"], tseed, const, pol, s) not in done_keys]
                    if not needed:
                        continue
                    ev_overrides = [
                        "experiment.seed=0",
                        f"experiment.save_root_dir=phase4_tmp/eval_{spec['tag']}_ts{tseed}_{pol}_{const}",
                        "v_sim_setting.num_v_nets=1000",
                        "training.num_train_epochs=0",
                        "training.use_cuda=true",
                        f"system.sagin_recovery_policy={pol}",
                        "logger.backends=[]",
                        "recorder.if_save_records=false",
                        "recorder.if_temp_save_records=false",
                    ] + spec["overrides"]
                    system = DynamicSAGINSystem.from_config(load_cont_cfg(ev_overrides, constellation=const))
                    sd = torch.load(ckpt, map_location=system.solver.device, weights_only=False)
                    state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
                    system.solver.policy.load_state_dict(state)
                    for s in needed:
                        r = eval_rich(system.solver, system.env, spec["name"], const, pol, 1000, s, tseed, ckpt)
                        assert r["num_active"] == 0, f"Active leak: {spec['name']} ts={tseed} {const} {pol} s={s}"
                        rows.append(r)
                        done_keys.add((spec["name"], tseed, const, pol, s))
                        with open(raw_csv, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(r.keys()))
                            w.writeheader()
                            w.writerows(rows)
                    sub = [x for x in rows if x["algorithm"] == spec["name"] and int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                    survs = [float(x["survival"]) * 100 for x in sub]
                    lrcs = [float(x["lrc"]) for x in sub]
                    affs = [float(x["affected_events"]) for x in sub]
                    print(f"  [EVAL {spec['name']:20s} ts={tseed:5d} | {const:8s} | {pol:7s}] Surv={np.mean(survs):.2f}+/-{np.std(survs):.2f}% LRC={np.mean(lrcs):.3f} Aff={np.mean(affs):.1f}", flush=True)

    # Hierarchical 3-train-seed summary
    summary = {}
    for mkey in args.models:
        aname = MODEL_SPECS[mkey]["name"]
        summary[aname] = {}
        for const in ("iridium", "oneweb", "starlink"):
            summary[aname][const] = {}
            for pol in ("migrate", "reroute"):
                per_train = []
                for tseed in args.train_seeds:
                    sub = [x for x in rows if x["algorithm"] == aname and int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                    if sub:
                        per_train.append({
                            "train_seed": tseed,
                            "surv_mean": float(np.mean([float(x["survival"]) * 100 for x in sub])),
                            "lrc_mean": float(np.mean([float(x["lrc"]) for x in sub])),
                            "lar_mean": float(np.mean([float(x["lar"]) for x in sub])),
                            "aff_mean": float(np.mean([float(x["affected_events"]) for x in sub])),
                            "aff_per_1k_vh": float(np.mean([float(x["aff_per_1000_vn_hours"]) for x in sub])),
                            "cost_mean": float(np.mean([float(x["reconfiguration_cost"]) for x in sub])),
                        })
                summary[aname][const][pol] = {
                    "n_train_seeds": len(per_train),
                    "per_train_seed": per_train,
                    "hier_surv_mean": round(float(np.mean([p["surv_mean"] for p in per_train])), 3) if per_train else 0.0,
                    "hier_surv_std": round(float(np.std([p["surv_mean"] for p in per_train])), 3) if per_train else 0.0,
                    "hier_lrc_mean": round(float(np.mean([p["lrc_mean"] for p in per_train])), 4) if per_train else 0.0,
                    "hier_lar_mean": round(float(np.mean([p["lar_mean"] for p in per_train])), 4) if per_train else 0.0,
                    "hier_aff_mean": round(float(np.mean([p["aff_mean"] for p in per_train])), 2) if per_train else 0.0,
                    "hier_cost_mean": round(float(np.mean([p["cost_mean"] for p in per_train])), 2) if per_train else 0.0,
                }
    sum_path = os.path.join(OUT_DIR, "phase4_multiseed_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPhase 4 multi-seed complete! Summary saved to {sum_path}", flush=True)


if __name__ == "__main__":
    main()
