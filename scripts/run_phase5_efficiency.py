"""Computational efficiency and online decision latency breakdown across solvers.

Strictly distinguishes:
  1) Pure neural forward / scoring latency (ms/step)
  2) Per-request embedding decision latency (Mean, P50, P95, P99 in ms/VN)
  3) End-to-end simulation runtime (s)
and decomposes per-request time into 7 components:
  [feature_extract, anchor_dijkstra, model_forward, action_mask, path_search, resource_commit, handover_recovery]
"""
import csv
import json
import os
import sys
import time
import numpy as np
import torch
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "baseline")
SEED0_ROOT = os.path.join(REPO, "results", "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)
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


def profile_model(name: str, overrides: list, ckpt_path: str, const: str, num_v_nets: int = 200, use_cuda: bool = True, dc_cfg=None):
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[const]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            "experiment.seed=0",
            f"experiment.save_root_dir=phase5_tmp/{name}_{const}",
            f"v_sim_setting.num_v_nets={num_v_nets}",
            "training.num_train_epochs=0",
            f"training.use_cuda={'true' if use_cuda else 'false'}",
            "system.sagin_recovery_policy=migrate",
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

    if use_cuda and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    system = DynamicSAGINSystem.from_config(cfg)
    env, solver = system.env, system.solver

    n_params = 0
    if hasattr(solver, "policy") and solver.policy is not None:
        n_params = sum(p.numel() for p in solver.policy.parameters())
        if ckpt_path and os.path.exists(ckpt_path):
            sd = torch.load(ckpt_path, map_location=solver.device, weights_only=False)
            state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
            solver.policy.load_state_dict(state)
        solver.eval()

    # Instrument 7-part timing accumulators (in ms)
    t_acc = {
        "feature_extract_ms": 0.0,
        "anchor_dijkstra_ms": 0.0,
        "model_forward_ms": 0.0,
        "action_mask_ms": 0.0,
        "path_search_ms": 0.0,
        "resource_commit_ms": 0.0,
        "handover_recovery_ms": 0.0,
    }
    n_forward_calls = 0

    # Wrap controller.link_mapper.route (path search) & node_mapper.place (commit)
    orig_route = env.controller.link_mapper.route
    def spy_route(*a, **kw):
        ts = time.perf_counter()
        out = orig_route(*a, **kw)
        t_acc["path_search_ms"] += (time.perf_counter() - ts) * 1000.0
        return out
    env.controller.link_mapper.route = spy_route

    orig_place = env.controller.node_mapper.place
    def spy_place(*a, **kw):
        ts = time.perf_counter()
        out = orig_place(*a, **kw)
        t_acc["resource_commit_ms"] += (time.perf_counter() - ts) * 1000.0
        return out
    env.controller.node_mapper.place = spy_place

    # Wrap handover recovery
    orig_handle = env._handle_affected_vn
    def spy_handle(*a, **kw):
        ts = time.perf_counter()
        out = orig_handle(*a, **kw)
        t_acc["handover_recovery_ms"] += (time.perf_counter() - ts) * 1000.0
        return out
    env._handle_affected_vn = spy_handle

    # Wrap neural policy forward if RL solver
    if hasattr(solver, "policy") and solver.policy is not None:
        orig_fwd = solver.policy.forward
        def spy_fwd(*a, **kw):
            nonlocal n_forward_calls
            if use_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            ts = time.perf_counter()
            out = orig_fwd(*a, **kw)
            if use_cuda and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_acc["model_forward_ms"] += (time.perf_counter() - ts) * 1000.0
            n_forward_calls += 1
            return out
        solver.policy.forward = spy_fwd
        if hasattr(solver.policy, "act"):
            orig_act = solver.policy.act
            def spy_act(*a, **kw):
                nonlocal n_forward_calls
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                out = orig_act(*a, **kw)
                if use_cuda and torch.cuda.is_available():
                    torch.cuda.synchronize()
                t_acc["model_forward_ms"] += (time.perf_counter() - ts) * 1000.0
                n_forward_calls += 1
                return out
            solver.policy.act = spy_act

    req_latencies_ms = []
    t_total0 = time.perf_counter()
    instance = env.reset(seed=0)
    while True:
        ts = time.perf_counter()
        sol = solver.solve(instance)
        req_latencies_ms.append((time.perf_counter() - ts) * 1000.0)
        instance, _, done, _ = env.step(sol)
        if done:
            break
    total_eval_s = time.perf_counter() - t_total0
    peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024 ** 2)) if (use_cuda and torch.cuda.is_available()) else 0.0

    total_solve_ms = float(sum(req_latencies_ms))
    accounted_solve_ms = t_acc["model_forward_ms"] + t_acc["path_search_ms"] + t_acc["resource_commit_ms"]
    t_acc["feature_extract_and_anchor_mask_ms"] = max(0.0, total_solve_ms - accounted_solve_ms)

    return {
        "algorithm": name,
        "constellation": const,
        "num_v_nets": num_v_nets,
        "params": n_params,
        "peak_gpu_mb": round(peak_gpu_mb, 2),
        "per_req_mean_ms": round(float(np.mean(req_latencies_ms)), 3),
        "per_req_p50_ms": round(float(np.percentile(req_latencies_ms, 50)), 3),
        "per_req_p95_ms": round(float(np.percentile(req_latencies_ms, 95)), 3),
        "per_req_p99_ms": round(float(np.percentile(req_latencies_ms, 99)), 3),
        "per_forward_ms": round(t_acc["model_forward_ms"] / max(n_forward_calls, 1), 3) if n_forward_calls > 0 else 0.0,
        "model_forward_per_req_ms": round(t_acc["model_forward_ms"] / num_v_nets, 3),
        "path_search_per_req_ms": round(t_acc["path_search_ms"] / num_v_nets, 3),
        "resource_commit_per_req_ms": round(t_acc["resource_commit_ms"] / num_v_nets, 3),
        "feat_anchor_mask_per_req_ms": round(t_acc["feature_extract_and_anchor_mask_ms"] / num_v_nets, 3),
        "handover_recovery_per_req_ms": round(t_acc["handover_recovery_ms"] / num_v_nets, 3),
        "end_to_end_eval_s": round(total_eval_s, 3),
    }


def main():
    best_dc_path = os.path.join(OUT_DIR, "phase1_dc_greedy_best_weights.json")
    dc_cfg = json.load(open(best_dc_path))["dc_cfg"] if os.path.exists(best_dc_path) else {"score_mode": "linear_comb"}

    flag_ckpt = os.path.join(REPO, "results", "checkpoints", "flag_vne_adapted", "seed_0", "best_model.pkl")
    specs = [
        ("PPO-DualGAT-Matched", ["solver.solver_name=ppo_dual_gat+"], os.path.join(SEED0_ROOT, "b1_dualgat_matched", "best_model.pkl"), True, None),
        ("FlagVNE-Adapted", ["solver.solver_name=flag_vne_adapted"], flag_ckpt if os.path.exists(flag_ckpt) else None, True, None),
        ("EFA-VNE", ["solver.solver_name=ppo_dual_gat_enhanced", "st_hgt.use_handover_risk_reward=true", "st_hgt.risk_mode=linear", "st_hgt.handover_risk_coef=0.20", "st_hgt.use_lifetime_aware_risk=false"], os.path.join(SEED0_ROOT, "b2_dualgat_enhanced", "best_model.pkl"), True, None),
        ("DC-Greedy", ["solver.solver_name=dc_greedy"], None, False, dc_cfg),
        ("B3-Full-ST-HGT", ["solver.solver_name=st_hgt_ppo", "st_hgt.use_hetero_rel=true", "st_hgt.hetero_mode=full", "st_hgt.use_ephemeris=true", "st_hgt.use_anchor_bias=true", "st_hgt.use_handover_risk_reward=true", "st_hgt.risk_mode=linear", "st_hgt.handover_risk_coef=0.20", "st_hgt.use_lifetime_aware_risk=false"], os.path.join(SEED0_ROOT, "b3_full_hetero_linear", "best_model.pkl"), True, None),
        ("B4-ST-HGT-Lite", ["solver.solver_name=st_hgt_ppo", "st_hgt.use_hetero_rel=true", "st_hgt.hetero_mode=edge_only", "st_hgt.use_ephemeris=true", "st_hgt.use_anchor_bias=true", "st_hgt.use_handover_risk_reward=true", "st_hgt.risk_mode=linear", "st_hgt.handover_risk_coef=0.20", "st_hgt.use_lifetime_aware_risk=false"], os.path.join(SEED0_ROOT, "b4_st_hgt_lite", "best_model.pkl"), True, None),
    ]

    rows = []
    for name, overrides, ckpt, cuda, dcfg in specs:
        for const in ("iridium", "oneweb", "starlink"):
            r = profile_model(name, overrides, ckpt, const, num_v_nets=200, use_cuda=cuda, dc_cfg=dcfg)
            rows.append(r)
            print(
                f"  [{name:20s} | {const:8s}] params={r['params']:9,d} VRAM={r['peak_gpu_mb']:6.1f}MB "
                f"req_p50={r['per_req_p50_ms']:6.2f}ms req_p95={r['per_req_p95_ms']:6.2f}ms "
                f"(fwd={r['model_forward_per_req_ms']:5.2f} route={r['path_search_per_req_ms']:5.2f} "
                f"feat/anc={r['feat_anchor_mask_per_req_ms']:5.2f} recov={r['handover_recovery_per_req_ms']:5.2f})",
                flush=True,
            )

    out_csv = os.path.join(OUT_DIR, "phase5_efficiency_breakdown.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT_DIR, "phase5_efficiency_breakdown.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nPhase 5 efficiency breakdown saved to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
