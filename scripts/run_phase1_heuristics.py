"""Heuristic baseline validation tuning and multi-constellation evaluation
for DC-Greedy, RCT-Greedy, and Ground-First on continuous 350-slot SGP4.
"""
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import numpy as np
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "baseline")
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

GIT_COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def run_one_eval(args):
    """Run a single continuous SGP4 evaluation and return summary metrics."""
    algo_name, solver_name, dc_cfg, const, policy, num_v_nets, seed = args
    os.chdir(REPO)
    gml, snap, nnodes = CONT_CONSTELLATIONS[const]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            f"experiment.seed={seed}",
            f"experiment.save_root_dir=phase1_tmp/{solver_name}_{const}_{policy}_s{seed}",
            f"v_sim_setting.num_v_nets={num_v_nets}",
            "training.num_train_epochs=0",
            "training.use_cuda=false",
            f"solver.solver_name={solver_name}",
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
    if dc_cfg:
        cfg.dc_greedy = dc_cfg
    cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)

    system = DynamicSAGINSystem.from_config(cfg)
    env, solver = system.env, system.solver

    # Track unique affected services, served_vn_seconds, and time-weighted layered utilization
    unique_aff = set()
    served_vn_sec = 0.0
    layer_util_acc = {0: 0.0, 1: 0.0, 2: 0.0}
    total_time_weight = 0.0
    prev_t = 0.0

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
    instance = env.reset(seed=seed)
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
        solution = solver.solve(instance)
        instance, reward, done, info = env.step(solution)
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

    lats = getattr(solver, "_last_decision_latencies_ms", [0.0]) or [0.0]
    cfg_hash = hashlib.md5(json.dumps({"solver": solver_name, "dc": dc_cfg}, sort_keys=True).encode()).hexdigest()[:10]

    return {
        "algorithm": algo_name,
        "algorithm_version": "v1.0",
        "git_commit": GIT_COMMIT[:10],
        "train_seed": -1,
        "validation_seed": 9999 if solver_name == "dc_greedy" else -1,
        "test_seed": seed,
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
        "rac": round(rac * 100.0, 2),
        "survival": round(surv * 100.0, 2),
        "lrc": round(lrc, 4),
        "lar": round(lar, 2),
        "affected_events": aff,
        "unique_affected_services": len(unique_aff),
        "reroute_count": rer_cnt,
        "migration_count": mig_cnt,
        "reconfiguration_cost": round(cost, 2),
        "served_vn_seconds": round(served_vn_sec, 1),
        "aff_per_1000_vn_hours": round(3.6e6 * aff / max(served_vn_sec, 1.0), 2),
        "ground_utilization": round(layer_util_acc[0] / max(total_time_weight, 1.0), 4),
        "haps_utilization": round(layer_util_acc[1] / max(total_time_weight, 1.0), 4),
        "leo_utilization": round(layer_util_acc[2] / max(total_time_weight, 1.0), 4),
        "decision_latency_mean": round(float(np.mean(lats)), 3),
        "decision_latency_p50": round(float(np.percentile(lats, 50)), 3),
        "decision_latency_p95": round(float(np.percentile(lats, 95)), 3),
        "decision_latency_p99": round(float(np.percentile(lats, 99)), 3),
        "eval_runtime": round(eval_sec, 2),
        "checkpoint_path": "none",
        "config_hash": cfg_hash,
    }


def tune_dc_greedy():
    """60-config Dirichlet weight search strictly on independent val_seed=9999 (200 VNs, Iridium)."""
    tune_csv = os.path.join(OUT_DIR, "phase1_dc_greedy_tuning.csv")
    best_json = os.path.join(OUT_DIR, "phase1_dc_greedy_best_weights.json")
    if os.path.exists(best_json):
        best = json.load(open(best_json, encoding="utf-8"))
        print(f">>> Reusing validation-tuned DC-Greedy weights: {best}", flush=True)
        return best["dc_cfg"]

    print("\n================ [PHASE 1A: DC-GREEDY 60-CONFIG VALIDATION TUNING (val_seed=9999)] ================", flush=True)
    rng = np.random.default_rng(2026)
    candidates = []
    for mode in ("linear_comb", "cost_exposure"):
        # Include equal weights + 29 Dirichlet samples per mode = 60 total
        w_list = [np.array([0.2, 0.2, 0.2, 0.2, 0.2])]
        for _ in range(29):
            w_list.append(rng.dirichlet(np.ones(5)))
        for idx, w in enumerate(w_list):
            dc_cfg = {
                "score_mode": mode,
                "w_c": round(float(w[0]), 4),
                "w_b": round(float(w[1]), 4),
                "w_a": round(float(w[2]), 4),
                "w_r": round(float(w[3]), 4),
                "w_d": round(float(w[4]), 4),
            }
            candidates.append((f"DC-Greedy_{mode}_{idx}", "dc_greedy", dc_cfg, "iridium", "migrate", 200, 9999))

    t0 = time.time()
    rows = []
    best_score = -1e9
    best_entry = None
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for cand, res in zip(candidates, ex.map(run_one_eval, candidates)):
            val_score = (res["survival"] / 100.0) + 0.3 * res["lrc"]
            entry = dict(cand[2])
            entry.update({
                "val_survival_%": res["survival"],
                "val_lrc": res["lrc"],
                "val_lar": res["lar"],
                "val_aff": res["affected_events"],
                "val_cost": res["reconfiguration_cost"],
                "val_score": round(val_score, 5),
            })
            rows.append(entry)
            if val_score > best_score:
                best_score = val_score
                best_entry = {"dc_cfg": cand[2], "val_score": round(val_score, 5), "metrics": entry}

    with open(tune_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    best_entry["tuning_wall_min"] = round((time.time() - t0) / 60.0, 2)
    with open(best_json, "w", encoding="utf-8") as f:
        json.dump(best_entry, f, indent=2)
    print(f"<<< DC-Greedy tuning DONE in {best_entry['tuning_wall_min']:.2f}m | BEST val_score={best_entry['val_score']:.5f} | cfg={best_entry['dc_cfg']}", flush=True)
    return best_entry["dc_cfg"]


def main():
    # 1. Smoke test all 3 heuristics on 30 VNs + assert N_active == 0
    print("\n================ [PHASE 1 SMOKE TEST (30 VNs)] ================", flush=True)
    for name, sname in [("DC-Greedy", "dc_greedy"), ("RCT-Greedy", "rct_greedy"), ("Ground-First", "ground_first")]:
        r = run_one_eval((name, sname, None, "iridium", "migrate", 30, 0))
        assert r["num_active"] == 0, f"Leak in {name}: active={r['num_active']}"
        print(f"  SMOKE OK [{name:12s}]: Surv={r['survival']:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']} active_end=0", flush=True)

    # 2. Tune DC-Greedy weights strictly on independent val_seed=9999
    best_dc_cfg = tune_dc_greedy()

    # 3. Formal 1000-VN x 5-seed x 3-constellation x (migrate, reroute) evaluation (4-way CPU parallel)
    print("\n================ [PHASE 1B: FORMAL 1000-VN x 5-SEED EVALUATION (90 RUNS)] ================", flush=True)
    seeds = [0, 1111, 2222, 3333, 4444]
    specs = [
        ("DC-Greedy", "dc_greedy", best_dc_cfg),
        ("RCT-Greedy", "rct_greedy", None),
        ("Ground-First", "ground_first", None),
    ]
    tasks = []
    for pol in ("migrate", "reroute"):
        for const in ("iridium", "oneweb", "starlink"):
            for aname, sname, dcfg in specs:
                for sd in seeds:
                    tasks.append((aname, sname, dcfg, const, pol, 1000, sd))

    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for r in ex.map(run_one_eval, tasks):
            all_rows.append(r)
            if len(all_rows) % 10 == 0 or len(all_rows) == len(tasks):
                print(f"  Progress: {len(all_rows)}/{len(tasks)} runs done ({(time.time()-t0)/60:.1f}m)", flush=True)

    raw_csv = os.path.join(OUT_DIR, "phase1_heuristics_raw.csv")
    with open(raw_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate summary
    summary = {}
    for pol in ("migrate", "reroute"):
        summary[pol] = {}
        print(f"\n--- Formal Phase 1 Summary ({pol}, 1000 VNs x 5 Seeds) ---", flush=True)
        for const in ("iridium", "oneweb", "starlink"):
            summary[pol][const] = {}
            for aname, _, _ in specs:
                sub = [r for r in all_rows if r["recovery_policy"] == pol and r["constellation"] == const and r["algorithm"] == aname]
                agg = {}
                for k in ("rac", "survival", "lrc", "lar", "affected_events", "unique_affected_services",
                          "num_dropped", "reconfiguration_cost", "aff_per_1000_vn_hours",
                          "ground_utilization", "haps_utilization", "leo_utilization",
                          "decision_latency_p50", "decision_latency_p95", "eval_runtime"):
                    vals = [x[k] for x in sub]
                    agg[k + "_mean"] = round(float(np.mean(vals)), 4)
                    agg[k + "_std"] = round(float(np.std(vals)), 4)
                summary[pol][const][aname] = agg
                print(
                    f"  {const:8s} | {aname:12s} | Surv={agg['survival_mean']:5.2f}±{agg['survival_std']:.2f}% | "
                    f"LRC={agg['lrc_mean']:.3f} | LAR={agg['lar_mean']:6.1f} | Aff={agg['affected_events_mean']:5.1f} | "
                    f"Drop={agg['num_dropped_mean']:4.1f} | Cost={agg['reconfiguration_cost_mean']:7.1f} | "
                    f"G/A/S util={agg['ground_utilization_mean']:.2f}/{agg['haps_utilization_mean']:.2f}/{agg['leo_utilization_mean']:.2f}",
                    flush=True,
                )

    with open(os.path.join(OUT_DIR, "phase1_heuristics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPHASE 1 COMPLETE in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
