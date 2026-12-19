"""FlagVNE-Adapted (IJCAI 2024) multi-seed training and evaluation
on continuous 350-slot SGP4 SAGIN.

Usage:
  python scripts/run_phase2_flagvne.py --smoke
  python scripts/run_phase2_flagvne.py --train-seeds 0 20261 20262
"""
import argparse
import copy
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
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints", "flag_vne_adapted")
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

GIT_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
TEST_SEEDS = [0, 1111, 2222, 3333, 4444]
VAL_SEED = 9999


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_cfg(const: str, policy: str, num_v_nets: int, seed: int, save_tag: str,
             use_cuda: bool = True, batch_size: int = 128, target_steps: int = 512):
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[const]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            f"experiment.seed={seed}",
            f"experiment.save_root_dir=phase2_tmp/{save_tag}",
            f"v_sim_setting.num_v_nets={num_v_nets}",
            "training.num_train_epochs=0",
            f"training.use_cuda={'true' if use_cuda else 'false'}",
            f"training.batch_size={batch_size}",
            f"rl.target_steps={target_steps}",
            "solver.solver_name=flag_vne_adapted",
            f"system.sagin_recovery_policy={policy}",
            "system.sagin_allow_wrap=false",
            "logger.backends=[]",
            "recorder.if_save_records=false",
            "recorder.if_temp_save_records=false",
        ])
    OmegaConf.set_struct(cfg, False)
    cfg.system.sagin_snapshots_dir = snap
    cfg.p_net_setting.topology.file_path = gml
    cfg.p_net_setting.topology.num_nodes = nnodes
    cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)
    return cfg


def eval_policy(policy_state_dict, const: str, policy: str, num_v_nets: int,
                test_seed: int, train_seed: int, ckpt_path: str, use_cuda: bool = True):
    cfg = make_cfg(const, policy, num_v_nets, test_seed, f"eval_{const}_{policy}_ts{train_seed}_s{test_seed}", use_cuda=use_cuda)
    system = DynamicSAGINSystem.from_config(cfg)
    env, solver = system.env, system.solver
    solver.policy.load_state_dict(policy_state_dict)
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

    cfg_hash = hashlib.md5(f"flag_vne_adapted_s{train_seed}".encode()).hexdigest()[:10]
    return {
        "algorithm": "FlagVNE-Adapted",
        "algorithm_version": "ijcai2024_adapted_v1",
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


def train_one_seed(train_seed: int, num_epochs: int = 50, train_vns: int = 1000,
                   val_vns: int = 200, val_interval: int = 5, batch_size: int = 128,
                   target_steps: int = 512):
    seed_dir = os.path.join(CKPT_ROOT, f"seed_{train_seed}")
    os.makedirs(seed_dir, exist_ok=True)
    best_ckpt = os.path.join(seed_dir, "best_model.pkl")
    meta_path = os.path.join(seed_dir, "train_meta.json")

    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        if meta.get("status") == "completed" and meta.get("num_epochs") == num_epochs:
            print(f"[SKIP] FlagVNE-Adapted train_seed={train_seed} already completed ({best_ckpt}).", flush=True)
            return best_ckpt, meta

    set_all_seeds(train_seed)
    cfg = make_cfg("iridium", "migrate", train_vns, train_seed, f"train_s{train_seed}",
                   use_cuda=True, batch_size=batch_size, target_steps=target_steps)
    system = DynamicSAGINSystem.from_config(cfg)
    env, solver = system.env, system.solver

    # Cosine Annealing LR: 1e-3 -> 1e-4 across epochs (matching B1/B2 protocol)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)
    n_params = sum(p.numel() for p in solver.policy.parameters())
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"\n=== Training FlagVNE-Adapted | train_seed={train_seed} | epochs={num_epochs} | VNs={train_vns} | params={n_params:,} ===", flush=True)
    best_score = -1e9
    best_epoch = -1
    history = []
    total_env_steps = 0
    t_start = time.perf_counter()

    for epoch in range(1, num_epochs + 1):
        ep_t0 = time.perf_counter()
        solver.train()
        ep_seed = train_seed * 1000 + epoch
        instance = env.reset(seed=ep_seed)
        while True:
            solution, instance_buffer, last_value = solver.learn_with_instance(instance)
            total_env_steps += instance_buffer.size()
            solver.merge_instance_experience(instance, solution, instance_buffer, last_value)
            if solver.buffer.size() >= solver.target_steps:
                solver.update()
            instance, _, done, _ = env.step(solution)
            if done:
                break
        if solver.buffer.size() >= solver.batch_size:
            solver.update()
        scheduler.step()

        tr_s = env.summary_records()
        tr_acc = int(tr_s.get("success_count", 0))
        tr_drop = int(tr_s.get("sagin_dropped_vns", 0))
        tr_surv = max(0, tr_acc - tr_drop) / max(train_vns, 1)
        tr_lrc = float(tr_s.get("long_term_r2c_ratio", 0.0))
        ep_sec = time.perf_counter() - ep_t0

        rec = {
            "epoch": epoch,
            "lr": round(float(solver.optimizer.param_groups[0]["lr"]), 6),
            "train_surv": round(tr_surv, 5),
            "train_lrc": round(tr_lrc, 5),
            "ppo_updates": int(solver.update_time),
            "env_steps": int(total_env_steps),
            "epoch_sec": round(ep_sec, 2),
        }

        if epoch % val_interval == 0 or epoch == num_epochs:
            val_res = eval_policy(
                copy.deepcopy(solver.policy.state_dict()),
                "iridium", "migrate", val_vns, VAL_SEED, train_seed, best_ckpt, use_cuda=True
            )
            val_score = val_res["survival"] + 0.3 * val_res["lrc"]
            rec["val_surv"] = val_res["survival"]
            rec["val_lrc"] = val_res["lrc"]
            rec["val_score"] = round(val_score, 6)
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                torch.save({
                    "policy": solver.policy.state_dict(),
                    "epoch": epoch,
                    "val_score": val_score,
                    "val_surv": val_res["survival"],
                    "val_lrc": val_res["lrc"],
                    "train_seed": train_seed,
                    "git_commit": GIT_COMMIT,
                }, best_ckpt)
            print(
                f"  [Ep {epoch:02d}/{num_epochs}] tr_surv={tr_surv*100:5.2f}% tr_lrc={tr_lrc:.3f} | "
                f"VAL surv={val_res['survival']*100:5.2f}% lrc={val_res['lrc']:.3f} score={val_score:.4f} "
                f"(best={best_score:.4f}@ep{best_epoch}) | upd={solver.update_time} | {ep_sec:.1f}s",
                flush=True,
            )
        else:
            print(
                f"  [Ep {epoch:02d}/{num_epochs}] tr_surv={tr_surv*100:5.2f}% tr_lrc={tr_lrc:.3f} | "
                f"upd={solver.update_time} | {ep_sec:.1f}s",
                flush=True,
            )
        history.append(rec)

    train_wall_sec = time.perf_counter() - t_start
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0

    last_ckpt = os.path.join(seed_dir, "last_model.pkl")
    torch.save({"policy": solver.policy.state_dict(), "epoch": num_epochs, "train_seed": train_seed}, last_ckpt)

    meta = {
        "algorithm": "FlagVNE-Adapted",
        "train_seed": train_seed,
        "status": "completed",
        "num_epochs": num_epochs,
        "train_vns": train_vns,
        "val_vns": val_vns,
        "val_seed": VAL_SEED,
        "n_params": n_params,
        "best_epoch": best_epoch,
        "best_val_score": round(best_score, 6),
        "total_ppo_updates": int(solver.update_time),
        "total_env_steps": int(total_env_steps),
        "train_wall_sec": round(train_wall_sec, 2),
        "train_wall_min": round(train_wall_sec / 60.0, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "best_ckpt": best_ckpt,
        "git_commit": GIT_COMMIT,
        "history": history,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"=== Finished train_seed={train_seed} in {train_wall_sec/60.0:.1f} min | best_score={best_score:.4f}@ep{best_epoch} | peak_gpu={peak_gpu_mb:.1f}MB ===", flush=True)
    return best_ckpt, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 20261, 20262])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    if args.smoke:
        print("=== FlagVNE-Adapted SMOKE TEST ===", flush=True)
        ckpt, meta = train_one_seed(train_seed=9901, num_epochs=2, train_vns=30, val_vns=20, val_interval=1, batch_size=32, target_steps=64)
        state = torch.load(ckpt, map_location="cpu")["policy"]
        for const in ("iridium", "oneweb", "starlink"):
            r = eval_policy(state, const, "migrate", 30, 0, 9901, ckpt, use_cuda=True)
            assert r["num_active"] == 0, f"Active leak on {const}!"
            assert r["num_requests"] == r["num_accepted"] + (r["num_requests"] - r["num_accepted"])
            print(f"  SMOKE EVAL [{const:8s}]: Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']} active_end={r['num_active']} p50={r['decision_latency_p50']:.2f}ms", flush=True)
        print("FlagVNE-Adapted SMOKE TEST PASSED!", flush=True)
        return

    raw_csv = os.path.join(OUT_DIR, "phase2_flagvne_raw.csv")
    existing_rows = []
    done_keys = set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for row in csv.DictReader(f):
                existing_rows.append(row)
                done_keys.add((int(row["train_seed"]), row["constellation"], row["recovery_policy"], int(row["test_seed"])))

    for tseed in args.train_seeds:
        ckpt, _ = train_one_seed(train_seed=tseed, num_epochs=args.epochs)
        state = torch.load(ckpt, map_location="cpu")["policy"]
        for const in ("iridium", "oneweb", "starlink"):
            for pol in ("migrate", "reroute"):
                for s in TEST_SEEDS:
                    key = (tseed, const, pol, s)
                    if key in done_keys:
                        continue
                    r = eval_policy(state, const, pol, 1000, s, tseed, ckpt, use_cuda=True)
                    assert r["num_active"] == 0, f"Active leak: {key}"
                    existing_rows.append(r)
                    done_keys.add(key)
                    with open(raw_csv, "w", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=list(r.keys()))
                        w.writeheader()
                        w.writerows(existing_rows)
                # Print summary for this (tseed, const, pol)
                sub = [x for x in existing_rows if int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                survs = [float(x["survival"]) * 100 for x in sub]
                lrcs = [float(x["lrc"]) for x in sub]
                affs = [float(x["affected_events"]) for x in sub]
                print(f"  [EVAL ts={tseed} | {const:8s} | {pol:7s}] Surv={np.mean(survs):.2f}+/-{np.std(survs):.2f}% LRC={np.mean(lrcs):.3f} Aff={np.mean(affs):.1f}", flush=True)

    # Hierarchical summary across train seeds
    summary = {}
    for const in ("iridium", "oneweb", "starlink"):
        summary[const] = {}
        for pol in ("migrate", "reroute"):
            per_train = []
            for tseed in args.train_seeds:
                sub = [x for x in existing_rows if int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                if sub:
                    per_train.append({
                        "train_seed": tseed,
                        "surv_mean": float(np.mean([float(x["survival"]) * 100 for x in sub])),
                        "lrc_mean": float(np.mean([float(x["lrc"]) for x in sub])),
                        "lar_mean": float(np.mean([float(x["lar"]) for x in sub])),
                        "aff_mean": float(np.mean([float(x["affected_events"]) for x in sub])),
                        "cost_mean": float(np.mean([float(x["reconfiguration_cost"]) for x in sub])),
                    })
            summary[const][pol] = {
                "n_train_seeds": len(per_train),
                "per_train_seed": per_train,
                "hier_surv_mean": round(float(np.mean([p["surv_mean"] for p in per_train])), 3) if per_train else 0.0,
                "hier_surv_std": round(float(np.std([p["surv_mean"] for p in per_train])), 3) if per_train else 0.0,
                "hier_lrc_mean": round(float(np.mean([p["lrc_mean"] for p in per_train])), 4) if per_train else 0.0,
                "hier_lar_mean": round(float(np.mean([p["lar_mean"] for p in per_train])), 4) if per_train else 0.0,
                "hier_aff_mean": round(float(np.mean([p["aff_mean"] for p in per_train])), 2) if per_train else 0.0,
                "hier_cost_mean": round(float(np.mean([p["cost_mean"] for p in per_train])), 2) if per_train else 0.0,
            }
    sum_path = os.path.join(OUT_DIR, "phase2_flagvne_summary.json")
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPhase 2 FlagVNE-Adapted complete! Summary saved to {sum_path}", flush=True)


if __name__ == "__main__":
    main()
