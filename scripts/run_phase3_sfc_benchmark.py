"""Unified SFC benchmark comparing ReViNE, PL-Rank, DC-Greedy,
PPO-DualGAT-Matched, FlagVNE-Adapted, and CARE.

Protocol:
  - Identical linear SFC workload (3-5 VNFs, CPU~U(5,25), BW~U(5,35), max_ltc~U(15,60)ms,
    Poisson arrival_rate=0.08, mean lifetime=500s) on continuous 350-slot SGP4.
  - All learning models trained FROM SCRATCH on the SFC distribution (never reusing
    general-VN checkpoints), with independent SFC validation (val_seed=9999).
  - Setting B (Duration-Unknown): no method observes true future holding lifetime.
  - Shared-recovery comparison (migrate & reroute) across Iridium-114, OneWeb-176, Starlink-264.

Usage:
  python scripts/run_phase3_sfc_benchmark.py --smoke
  python scripts/run_phase3_sfc_benchmark.py --train-seeds 0 20261 20262 --epochs 50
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
CKPT_ROOT = os.path.join(REPO, "results", "checkpoints", "sfc_benchmark")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CKPT_ROOT, exist_ok=True)
sys.path.insert(0, REPO)

# Register ReViNE solver before Hydra/DynamicSAGINSystem builds solver
import baselines.revine.revine_solver  # noqa: F401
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


def convert_env_v_nets_to_sfc(env, seed: int):
    """
    Transform every generated VN in env.v_net_simulator.v_nets into a linear SFC chain
    of 3-5 VNFs (0-1-2-...-(L-1)) with identical CPU/BW/max_ltc distributions and
    deterministic (sfc_src_p, sfc_dst_p) ground endpoints.
    """
    rng = random.Random(seed * 10007 + 42)
    ground_nodes = [n for n, d in env.p_net.nodes(data=True) if int(d.get("layer", 0)) == 0]
    if len(ground_nodes) < 2:
        ground_nodes = list(env.p_net.nodes)

    for v_net in env.v_net_simulator.v_nets:
        sfc_len = rng.randint(3, 5)
        # Preserve original attributes distribution
        old_nodes = sorted(list(v_net.nodes))
        # Remove extra nodes or add missing nodes to reach exact sfc_len
        for n in list(v_net.nodes):
            if n >= sfc_len:
                v_net.remove_node(n)
        for n in range(sfc_len):
            if n not in v_net.nodes:
                v_net.add_node(n, cpu=int(rng.randint(5, 25)))
            else:
                v_net.nodes[n]["cpu"] = int(v_net.nodes[n].get("cpu", rng.randint(5, 25)))

        # Replace edges with exact linear SFC chain: 0-1, 1-2, ..., (L-2)-(L-1)
        v_net.remove_edges_from(list(v_net.edges))
        for i in range(sfc_len - 1):
            v_net.add_edge(
                i, i + 1,
                bw=int(rng.randint(5, 35)),
                ltc=float(rng.randint(15, 60)),
            )
        src_p, dst_p = rng.sample(ground_nodes, 2)
        v_net.graph["sfc_src_p"] = int(src_p)
        v_net.graph["sfc_dst_p"] = int(dst_p)
        # Recompute cached total_cpu / total_bw if present
        if hasattr(v_net, "total_node_resource_demand"):
            v_net.graph["total_cpu"] = sum(v_net.nodes[n]["cpu"] for n in v_net.nodes)
        if hasattr(v_net, "total_link_resource_demand"):
            v_net.graph["total_bw"] = sum(v_net.edges[e]["bw"] for e in v_net.edges)


def reset_sfc_env(env, seed: int):
    """Reset env and convert generated VNs into deterministic linear SFCs."""
    inst = env.reset(seed=seed)
    convert_env_v_nets_to_sfc(env, seed)
    # Refresh current instance v_net reference
    inst["v_net"] = env.v_net
    return inst


def make_cfg(const: str, policy: str, num_v_nets: int, seed: int, save_tag: str,
             overrides: list, use_cuda: bool = True, dc_cfg=None):
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[const]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            f"experiment.seed={seed}",
            f"experiment.save_root_dir=phase3_sfc_tmp/{save_tag}",
            f"v_sim_setting.num_v_nets={num_v_nets}",
            "training.num_train_epochs=0",
            f"training.use_cuda={'true' if use_cuda else 'false'}",
            f"system.sagin_recovery_policy={policy}",
            "system.sagin_allow_wrap=false",
            "logger.backends=[]",
            "recorder.if_save_records=false",
            "recorder.if_temp_save_records=false",
        ] + overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.system.sagin_snapshots_dir = snap
    cfg.p_net_setting.topology.file_path = gml
    cfg.p_net_setting.topology.num_nodes = nnodes
    if dc_cfg:
        cfg.dc_greedy = dc_cfg
    cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)
    return cfg


def eval_sfc(solver, env, algo_name: str, const: str, policy: str, num_v_nets: int,
             test_seed: int, train_seed: int, ckpt_path: str):
    if hasattr(solver, "eval"):
        solver.eval()
    served_vn_sec = 0.0
    unique_aff = set()
    lats = []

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
        inst = reset_sfc_env(env, seed=test_seed)
        while True:
            ts = time.perf_counter()
            sol = solver.solve(inst)
            lats.append((time.perf_counter() - ts) * 1000.0)
            inst, _, done, _ = env.step(sol)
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
    assert n_act == 0, f"Active leak on SFC {algo_name} {const} {policy} s={test_seed}"
    return {
        "algorithm": algo_name,
        "git_commit": GIT_COMMIT[:10],
        "train_seed": train_seed,
        "validation_seed": VAL_SEED,
        "test_seed": test_seed,
        "constellation": const,
        "recovery_policy": policy,
        "workload_type": "sfc_3_5",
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
        "decision_latency_p50": round(float(np.percentile(lats, 50)), 4),
        "decision_latency_p95": round(float(np.percentile(lats, 95)), 4),
        "eval_runtime": round(eval_sec, 3),
        "checkpoint_path": ckpt_path,
    }


def train_revine_sfc(train_seed: int, num_epochs: int = 50, train_vns: int = 1000,
                     val_vns: int = 200, val_every: int = 5):
    ckpt_dir = os.path.join(CKPT_ROOT, "revine_dqn", f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        if json.load(open(meta_path)).get("status") == "completed":
            print(f"[SKIP] ReViNE-Reimpl SFC train_seed={train_seed} already completed.", flush=True)
            return best_ckpt

    set_all_seeds(train_seed)
    cfg = make_cfg("iridium", "migrate", train_vns, train_seed, f"revine_tr_s{train_seed}", ["solver.solver_name=revine_dqn"], use_cuda=True)
    system = DynamicSAGINSystem.from_config(cfg)
    solver, env = system.solver, system.env
    val_env = DynamicSAGINSystem.from_config(
        make_cfg("iridium", "migrate", val_vns, VAL_SEED, f"revine_val_s{train_seed}", ["solver.solver_name=revine_dqn"], use_cuda=True)
    ).env

    n_params = sum(p.numel() for p in solver.q_net.parameters())
    print(f"\n=== TRAIN ReViNE-Reimpl (DQN) on SFC | train_seed={train_seed} | {train_vns} SFCs x {num_epochs} Ep | params={n_params:,} ===", flush=True)
    best_score = -1e9
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, num_epochs + 1):
        solver.train()
        inst = reset_sfc_env(env, seed=train_seed * 1000 + ep)
        while True:
            sol = solver.solve(inst)
            solver.record_and_learn()
            inst, _, done, _ = env.step(sol)
            if done:
                break
        solver.decay_epsilon()
        if ep % val_every == 0 or ep == num_epochs:
            vm = eval_sfc(solver, val_env, "ReViNE-Reimpl", "iridium", "migrate", val_vns, VAL_SEED, train_seed, best_ckpt)
            val_score = vm["survival"] + 0.3 * vm["lrc"]
            is_best = val_score >= best_score
            if is_best:
                best_score = val_score
                best_ep = ep
                torch.save({"q_net": solver.q_net.state_dict(), "epoch": ep, "val_score": val_score}, best_ckpt)
            print(
                f"  [ReViNE Ep {ep:02d}/{num_epochs}] eps={solver.epsilon:.3f} upd={solver.update_steps} | "
                f"VAL Surv={vm['survival']*100:5.2f}% LRC={vm['lrc']:.3f} Aff={vm['affected_events']:3d} score={val_score:.4f}"
                f"{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    with open(meta_path, "w") as f:
        json.dump({
            "algorithm": "ReViNE-Reimpl", "train_seed": train_seed, "status": "completed",
            "n_params": n_params, "best_epoch": best_ep, "best_val_score": round(best_score, 6),
            "dqn_updates": solver.update_steps, "train_wall_min": train_min, "best_ckpt": best_ckpt,
        }, f, indent=2)
    return best_ckpt


def train_ppo_sfc(algo_key: str, algo_name: str, overrides: list, train_seed: int,
                  num_epochs: int = 50, train_vns: int = 1000, val_vns: int = 200, val_every: int = 5):
    ckpt_dir = os.path.join(CKPT_ROOT, algo_key, f"seed_{train_seed}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_ckpt = os.path.join(ckpt_dir, "best_model.pkl")
    meta_path = os.path.join(ckpt_dir, "train_meta.json")
    if os.path.exists(best_ckpt) and os.path.exists(meta_path):
        if json.load(open(meta_path)).get("status") == "completed":
            print(f"[SKIP] {algo_name} SFC train_seed={train_seed} already completed.", flush=True)
            return best_ckpt

    set_all_seeds(train_seed)
    cfg = make_cfg("iridium", "migrate", train_vns, train_seed, f"{algo_key}_tr_s{train_seed}", overrides, use_cuda=True)
    system = DynamicSAGINSystem.from_config(cfg)
    solver, env = system.solver, system.env
    val_env = DynamicSAGINSystem.from_config(
        make_cfg("iridium", "migrate", val_vns, VAL_SEED, f"{algo_key}_val_s{train_seed}", overrides, use_cuda=True)
    ).env

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(solver.optimizer, T_max=num_epochs, eta_min=1e-4)
    n_params = sum(p.numel() for p in solver.policy.parameters())
    print(f"\n=== TRAIN {algo_name} on SFC | train_seed={train_seed} | {train_vns} SFCs x {num_epochs} Ep | params={n_params:,} ===", flush=True)
    best_score = -1e9
    best_ep = 0
    t0 = time.perf_counter()

    for ep in range(1, num_epochs + 1):
        solver.train()
        solver.training_epoch_id = ep - 1
        inst = reset_sfc_env(env, seed=train_seed * 1000 + ep)
        did_upd = False
        while True:
            sol, ibuf, last_v = solver.learn_with_instance(inst)
            solver.merge_instance_experience(inst, sol, ibuf, last_v)
            if solver.buffer.size() >= solver.target_steps:
                solver.update()
                did_upd = True
            inst, _, done, _ = env.step(sol)
            if done:
                break
        if did_upd:
            scheduler.step()
        if ep % val_every == 0 or ep == num_epochs:
            vm = eval_sfc(solver, val_env, algo_name, "iridium", "migrate", val_vns, VAL_SEED, train_seed, best_ckpt)
            val_score = vm["survival"] + 0.3 * vm["lrc"]
            is_best = val_score >= best_score
            if is_best:
                best_score = val_score
                best_ep = ep
                torch.save({"policy": solver.policy.state_dict(), "epoch": ep, "val_score": val_score}, best_ckpt)
            print(
                f"  [{algo_name:16s} Ep {ep:02d}/{num_epochs}] upd={solver.update_time} | "
                f"VAL Surv={vm['survival']*100:5.2f}% LRC={vm['lrc']:.3f} Aff={vm['affected_events']:3d} score={val_score:.4f}"
                f"{' *BEST*' if is_best else ''} | t={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    train_min = round((time.perf_counter() - t0) / 60.0, 2)
    with open(meta_path, "w") as f:
        json.dump({
            "algorithm": algo_name, "train_seed": train_seed, "status": "completed",
            "n_params": n_params, "best_epoch": best_ep, "best_val_score": round(best_score, 6),
            "ppo_updates": int(solver.update_time), "train_wall_min": train_min, "best_ckpt": best_ckpt,
        }, f, indent=2)
    return best_ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-seeds", type=int, nargs="+", default=[0, 20261, 20262])
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    best_dc_path = os.path.join(OUT_DIR, "phase1_dc_greedy_best_weights.json")
    dc_cfg = json.load(open(best_dc_path))["dc_cfg"] if os.path.exists(best_dc_path) else {"score_mode": "cost_exposure"}

    ppo_specs = [
        ("efa_vne", "EFA-VNE", [
            "solver.solver_name=ppo_dual_gat_enhanced",
            "st_hgt.use_handover_risk_reward=true",
            "st_hgt.risk_mode=linear",
            "st_hgt.handover_risk_coef=0.20",
            "st_hgt.use_lifetime_aware_risk=false",
        ]),
        ("flag_vne", "FlagVNE-Adapted", ["solver.solver_name=flag_vne_adapted"]),
        ("b1_dualgat", "PPO-DualGAT-Matched", ["solver.solver_name=ppo_dual_gat+"]),
    ]

    if args.smoke:
        print("=== PHASE 3 UNIFIED SFC SMOKE TEST (30 SFCs, 2 Ep) ===", flush=True)
        # 1) Heuristics
        for aname, ovs, dcfg in [
            ("PL-Rank", ["solver.solver_name=pl_rank"], None),
            ("DC-Greedy", ["solver.solver_name=dc_greedy"], dc_cfg),
        ]:
            sys_h = DynamicSAGINSystem.from_config(make_cfg("iridium", "migrate", 30, 0, f"smoke_{aname}", ovs, use_cuda=False, dc_cfg=dcfg))
            r = eval_sfc(sys_h.solver, sys_h.env, aname, "iridium", "migrate", 30, 0, -1, "none")
            print(f"  SMOKE [{aname:20s} | iridium ]: Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']} active_end={r['num_active']}", flush=True)
        # 2) ReViNE-Reimpl train + 3-const zero-shot eval
        r_ckpt = train_revine_sfc(9901, num_epochs=2, train_vns=30, val_vns=20, val_every=1)
        for const in ("iridium", "oneweb", "starlink"):
            sys_r = DynamicSAGINSystem.from_config(make_cfg(const, "migrate", 30, 0, f"smoke_revine_{const}", ["solver.solver_name=revine_dqn"], use_cuda=True))
            sys_r.solver.q_net.load_state_dict(torch.load(r_ckpt, map_location=sys_r.solver.device, weights_only=False)["q_net"])
            r = eval_sfc(sys_r.solver, sys_r.env, "ReViNE-Reimpl", const, "migrate", 30, 0, 9901, r_ckpt)
            print(f"  SMOKE [ReViNE-Reimpl        | {const:8s}]: Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']} active_end={r['num_active']}", flush=True)
        # 3) EFA-VNE quick smoke on SFC
        e_ckpt = train_ppo_sfc("smoke_efa", "EFA-VNE", ppo_specs[0][2], 9901, num_epochs=1, train_vns=30, val_vns=20, val_every=1)
        sys_e = DynamicSAGINSystem.from_config(make_cfg("iridium", "migrate", 30, 0, "smoke_efa_ev", ppo_specs[0][2], use_cuda=True))
        sys_e.solver.policy.load_state_dict(torch.load(e_ckpt, map_location=sys_e.solver.device, weights_only=False)["policy"])
        r = eval_sfc(sys_e.solver, sys_e.env, "EFA-VNE", "iridium", "migrate", 30, 0, 9901, e_ckpt)
        print(f"  SMOKE [EFA-VNE              | iridium ]: Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']} active_end={r['num_active']}", flush=True)
        print("PHASE 3 SFC SMOKE TEST PASSED!", flush=True)
        return

    raw_csv = os.path.join(OUT_DIR, "phase3_sfc_raw.csv")
    rows, done_keys = [], set()
    if os.path.exists(raw_csv):
        with open(raw_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done_keys.add((r["algorithm"], int(r["train_seed"]), r["constellation"], r["recovery_policy"], int(r["test_seed"])))

    def save_row(r):
        rows.append(r)
        done_keys.add((r["algorithm"], int(r["train_seed"]), r["constellation"], r["recovery_policy"], int(r["test_seed"])))
        with open(raw_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r.keys()))
            w.writeheader()
            w.writerows(rows)

    # 1) Heuristics (PL-Rank, DC-Greedy)
    for aname, ovs, dcfg in [
        ("PL-Rank", ["solver.solver_name=pl_rank"], None),
        ("DC-Greedy", ["solver.solver_name=dc_greedy"], dc_cfg),
    ]:
        for const in ("iridium", "oneweb", "starlink"):
            for pol in ("migrate", "reroute"):
                needed = [s for s in TEST_SEEDS if (aname, -1, const, pol, s) not in done_keys]
                if not needed:
                    continue
                sys_h = DynamicSAGINSystem.from_config(make_cfg(const, pol, 1000, 0, f"sfc_{aname}_{const}_{pol}", ovs, use_cuda=False, dc_cfg=dcfg))
                for s in needed:
                    save_row(eval_sfc(sys_h.solver, sys_h.env, aname, const, pol, 1000, s, -1, "none"))
                sub = [x for x in rows if x["algorithm"] == aname and x["constellation"] == const and x["recovery_policy"] == pol]
                print(f"  [SFC {aname:20s} | {const:8s} | {pol:7s}] Surv={np.mean([float(x['survival'])*100 for x in sub]):.2f}% LRC={np.mean([float(x['lrc']) for x in sub]):.3f} Aff={np.mean([float(x['affected_events']) for x in sub]):.1f}", flush=True)

    # 2) ReViNE-Reimpl (3 independent training seeds)
    for tseed in args.train_seeds:
        ckpt = train_revine_sfc(tseed, num_epochs=args.epochs)
        for const in ("iridium", "oneweb", "starlink"):
            for pol in ("migrate", "reroute"):
                needed = [s for s in TEST_SEEDS if ("ReViNE-Reimpl", tseed, const, pol, s) not in done_keys]
                if not needed:
                    continue
                sys_r = DynamicSAGINSystem.from_config(make_cfg(const, pol, 1000, 0, f"sfc_revine_ts{tseed}_{const}_{pol}", ["solver.solver_name=revine_dqn"], use_cuda=True))
                sys_r.solver.q_net.load_state_dict(torch.load(ckpt, map_location=sys_r.solver.device, weights_only=False)["q_net"])
                for s in needed:
                    save_row(eval_sfc(sys_r.solver, sys_r.env, "ReViNE-Reimpl", const, pol, 1000, s, tseed, ckpt))
                sub = [x for x in rows if x["algorithm"] == "ReViNE-Reimpl" and int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                print(f"  [SFC ReViNE-Reimpl ts={tseed:5d} | {const:8s} | {pol:7s}] Surv={np.mean([float(x['survival'])*100 for x in sub]):.2f}% LRC={np.mean([float(x['lrc']) for x in sub]):.3f} Aff={np.mean([float(x['affected_events']) for x in sub]):.1f}", flush=True)

    # 3) PPO Learning Baselines retrained from scratch on SFC (EFA-VNE, FlagVNE-Adapted, PPO-DualGAT-Matched)
    for akey, aname, ovs in ppo_specs:
        for tseed in args.train_seeds:
            ckpt = train_ppo_sfc(akey, aname, ovs, tseed, num_epochs=args.epochs)
            for const in ("iridium", "oneweb", "starlink"):
                for pol in ("migrate", "reroute"):
                    needed = [s for s in TEST_SEEDS if (aname, tseed, const, pol, s) not in done_keys]
                    if not needed:
                        continue
                    sys_p = DynamicSAGINSystem.from_config(make_cfg(const, pol, 1000, 0, f"sfc_{akey}_ts{tseed}_{const}_{pol}", ovs, use_cuda=True))
                    sys_p.solver.policy.load_state_dict(torch.load(ckpt, map_location=sys_p.solver.device, weights_only=False)["policy"])
                    for s in needed:
                        save_row(eval_sfc(sys_p.solver, sys_p.env, aname, const, pol, 1000, s, tseed, ckpt))
                    sub = [x for x in rows if x["algorithm"] == aname and int(x["train_seed"]) == tseed and x["constellation"] == const and x["recovery_policy"] == pol]
                    print(f"  [SFC {aname:20s} ts={tseed:5d} | {const:8s} | {pol:7s}] Surv={np.mean([float(x['survival'])*100 for x in sub]):.2f}% LRC={np.mean([float(x['lrc']) for x in sub]):.3f} Aff={np.mean([float(x['affected_events']) for x in sub]):.1f}", flush=True)

    print(f"\nPhase 3 Unified SFC Benchmark complete! Saved to {raw_csv}", flush=True)


if __name__ == "__main__":
    main()
