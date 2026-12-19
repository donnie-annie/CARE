"""Extended sensitivity evaluation:
  1) Traffic load sensitivity (arrival_rate in {0.04, 0.08, 0.12, 0.16} req/s)
  2) Shifted orbital starting epochs (+6h, +12h, +24h) on Iridium-114 and Starlink-264.
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import torch
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "results", "baseline")
SEED0_ROOT = os.path.join(REPO, "results", "checkpoints")
os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "datasets", "sagin"))

from hydra import compose, initialize_config_dir
from virne.utils.config import add_simulation_into_config, generate_run_id
from virne.system import DynamicSAGINSystem
import build_continuous_constellations as bcc

CONST_SPECS = {
    "iridium":  ("IRIDIUM",  6, 11,  780.0, 86.4, 180.0, False, 114),
    "starlink": ("STARLINK", 12, 18, 550.0, 53.0, 360.0, True,  264),
}


def ensure_extended_snapshots(const: str, num_slots: int = 600, offset_hours: int = 0):
    """Build extended-duration or time-shifted continuous SGP4 snapshots if missing."""
    tag = f"{const}_slots{num_slots}_h{offset_hours}"
    sub_dir = os.path.join(REPO, "datasets", "sagin", "continuous_ext", tag)
    snap_dir = os.path.join(sub_dir, "snapshots")
    gml_path = os.path.join(sub_dir, f"sagin_geant_{tag}.gml")
    if os.path.exists(gml_path) and os.path.exists(os.path.join(snap_dir, f"snapshot_{num_slots - 1:04d}.gml")):
        return gml_path, snap_dir

    prefix, n_planes, spp, alt, inc, raan, wrap_ip, _ = CONST_SPECS[const]
    orig_root = bcc.CONT_ROOT
    orig_dt = bcc.datetime
    try:
        bcc.CONT_ROOT = os.path.join(REPO, "datasets", "sagin", "continuous_ext")
        if offset_hours != 0:
            class ShiftedDatetime(datetime):
                def __new__(cls, *args, **kwargs):
                    d = datetime(*args, **kwargs)
                    if args[:3] == (2026, 1, 1):
                        return d + timedelta(hours=offset_hours)
                    return d
            bcc.datetime = ShiftedDatetime
        bcc.build_continuous_constellation(
            key=tag, prefix=prefix, num_planes=n_planes, sats_per_plane=spp,
            altitude_km=alt, inclination_deg=inc, raan_span_deg=raan,
            wrap_interplane=wrap_ip, num_sim_snapshots=num_slots, horizon=10,
            step_seconds=60, min_elevation_deg=15.0, seed=0,
        )
    finally:
        bcc.CONT_ROOT = orig_root
        bcc.datetime = orig_dt
    return gml_path, snap_dir


def eval_frozen(algo_name: str, overrides: list, ckpt_path: str, const: str,
                gml: str, snap: str, arrival_rate: float, orbital_epoch: str,
                test_seed: int, use_cuda: bool = True, dc_cfg=None):
    os.chdir(REPO)
    nnodes = CONST_SPECS[const][-1]
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            f"experiment.seed={test_seed}",
            f"experiment.save_root_dir=phase6_tmp/{algo_name}_{const}_r{arrival_rate}_{orbital_epoch}_s{test_seed}",
            "v_sim_setting.num_v_nets=1000",
            f"v_sim_setting.arrival_rate.rate={arrival_rate}",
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

    system = DynamicSAGINSystem.from_config(cfg)
    env, solver = system.env, system.solver
    if hasattr(solver, "policy") and solver.policy is not None and ckpt_path and os.path.exists(ckpt_path):
        sd = torch.load(ckpt_path, map_location=solver.device, weights_only=False)
        state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
        solver.policy.load_state_dict(state)
        solver.eval()

    served_vn_sec = 0.0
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

    lats = []
    t0 = time.perf_counter()
    inst = env.reset(seed=test_seed)
    while True:
        ts = time.perf_counter()
        sol = solver.solve(inst)
        lats.append((time.perf_counter() - ts) * 1000.0)
        inst, _, done, _ = env.step(sol)
        if done:
            break
    eval_sec = time.perf_counter() - t0
    s = env.summary_records()
    n_arr = int(s.get("v_net_count", 1000))
    n_acc = int(s.get("success_count", 0))
    n_drop = int(s.get("sagin_dropped_vns", 0))
    n_act = len(env.active_v_nets)
    n_comp = max(0, n_acc - n_drop)
    aff = int(s.get("sagin_affected_vns", 0))
    assert n_act == 0, f"Active leak: {algo_name} {const} r={arrival_rate} ep={orbital_epoch}"
    return {
        "algorithm": algo_name,
        "constellation": const,
        "arrival_rate": arrival_rate,
        "orbital_epoch": orbital_epoch,
        "test_seed": test_seed,
        "rac": round(n_acc / max(n_arr, 1), 6),
        "survival": round(n_comp / max(n_arr, 1), 6),
        "lrc": round(float(s.get("long_term_r2c_ratio", 0.0)), 6),
        "lar": round(float(s.get("long_term_avg_time_revenue", 0.0)), 6),
        "affected_events": aff,
        "aff_per_1000_vn_hours": round(3.6e6 * aff / max(served_vn_sec, 1.0), 4),
        "num_dropped": n_drop,
        "reconfiguration_cost": round(float(s.get("sagin_migration_cost", 0.0)), 4),
        "decision_latency_p50": round(float(np.percentile(lats, 50)), 4),
        "eval_runtime": round(eval_sec, 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["load", "epoch", "both"], default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1111, 2222])
    args = parser.parse_args()

    best_dc_path = os.path.join(OUT_DIR, "phase1_dc_greedy_best_weights.json")
    dc_cfg = json.load(open(best_dc_path))["dc_cfg"] if os.path.exists(best_dc_path) else {"score_mode": "cost_exposure"}
    flag_ckpt = os.path.join(REPO, "results", "checkpoints", "flag_vne_adapted", "seed_0", "best_model.pkl")

    models = [
        ("EFA-VNE", ["solver.solver_name=ppo_dual_gat_enhanced", "st_hgt.use_handover_risk_reward=true", "st_hgt.risk_mode=linear", "st_hgt.handover_risk_coef=0.20", "st_hgt.use_lifetime_aware_risk=false"], os.path.join(SEED0_ROOT, "b2_dualgat_enhanced", "best_model.pkl"), True, None),
        ("PPO-DualGAT-Matched", ["solver.solver_name=ppo_dual_gat+"], os.path.join(SEED0_ROOT, "b1_dualgat_matched", "best_model.pkl"), True, None),
        ("FlagVNE-Adapted", ["solver.solver_name=flag_vne_adapted"], flag_ckpt, True, None),
        ("DC-Greedy", ["solver.solver_name=dc_greedy"], None, False, dc_cfg),
    ]

    out_csv = os.path.join(OUT_DIR, "phase6_extended_raw.csv")
    rows, done = [], set()
    if os.path.exists(out_csv):
        with open(out_csv, "r", newline="") as f:
            for r in csv.DictReader(f):
                rows.append(r)
                done.add((r["algorithm"], r["constellation"], float(r["arrival_rate"]), r["orbital_epoch"], int(r["test_seed"])))

    if args.mode in ("load", "both"):
        for const in ("iridium", "starlink"):
            for rate in (0.04, 0.08, 0.12, 0.16):
                slots = 600 if rate <= 0.04 else 350
                if slots > 350:
                    gml, snap = ensure_extended_snapshots(const, num_slots=slots, offset_hours=0)
                else:
                    gml = os.path.join(REPO, "datasets", "sagin", "continuous", const, f"sagin_geant_{const}.gml")
                    snap = os.path.join(REPO, "datasets", "sagin", "continuous", const, "snapshots")
                for aname, ovs, ckpt, cuda, dcfg in models:
                    if ckpt and not os.path.exists(ckpt):
                        continue
                    for sd in args.seeds:
                        k = (aname, const, rate, "t+0h", sd)
                        if k in done:
                            continue
                        r = eval_frozen(aname, ovs, ckpt, const, gml, snap, rate, "t+0h", sd, use_cuda=cuda, dc_cfg=dcfg)
                        rows.append(r)
                        done.add(k)
                        with open(out_csv, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(r.keys()))
                            w.writeheader()
                            w.writerows(rows)
                        print(f"[LOAD] {aname:20s} | {const:8s} | eta={rate:.2f} | s={sd:4d} -> Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']}", flush=True)

    if args.mode in ("epoch", "both"):
        for const in ("iridium", "starlink"):
            for hrs in (6, 12, 24):
                gml, snap = ensure_extended_snapshots(const, num_slots=350, offset_hours=hrs)
                for aname, ovs, ckpt, cuda, dcfg in models:
                    if ckpt and not os.path.exists(ckpt):
                        continue
                    for sd in args.seeds:
                        k = (aname, const, 0.08, f"t+{hrs}h", sd)
                        if k in done:
                            continue
                        r = eval_frozen(aname, ovs, ckpt, const, gml, snap, 0.08, f"t+{hrs}h", sd, use_cuda=cuda, dc_cfg=dcfg)
                        rows.append(r)
                        done.add(k)
                        with open(out_csv, "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=list(r.keys()))
                            w.writeheader()
                            w.writerows(rows)
                        print(f"[EPOCH] {aname:20s} | {const:8s} | +{hrs:2d}h | s={sd:4d} -> Surv={r['survival']*100:5.2f}% LRC={r['lrc']:.3f} Aff={r['affected_events']}", flush=True)

    print(f"\nPhase 6 extended experiments complete! Saved to {out_csv}", flush=True)


if __name__ == "__main__":
    main()
