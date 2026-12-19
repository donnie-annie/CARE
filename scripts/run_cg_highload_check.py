"""Fast frozen comparison: CARE (Full) vs CARE w/o CG on high-load Starlink-264 (eta=0.16,
where Ground/HAPS saturate and LEO offloading increases), 5 matched test seeds, migrate & reroute."""
import csv
import os
import sys
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(REPO, "results", "baseline", "care_cg_highload_check.csv")
sys.path.insert(0, REPO)

from virne.system import DynamicSAGINSystem
from scripts.run_care_ablation import BASE_CARE_OVERRIDES, eval_rich, load_cont_cfg

FULL_CKPT = os.path.join(REPO, "results", "checkpoints", "b2_dualgat_enhanced", "best_model.pkl")
WOCG_CKPT = os.path.join(REPO, "results", "checkpoints", "care_ablation", "wo_cg", "seed_0", "best_model.pkl")
SEEDS = [0, 1111, 2222, 3333, 4444]

MODELS = [
    ("full", "CARE (Full)", FULL_CKPT, BASE_CARE_OVERRIDES + [
        "st_hgt.use_ephemeris=true", "st_hgt.use_anchor_bias=true",
        "st_hgt.use_handover_risk_reward=true", "+st_hgt.anchor_bw_filter=true",
    ]),
    ("wo_cg", "CARE w/o CG", WOCG_CKPT, BASE_CARE_OVERRIDES + [
        "st_hgt.use_ephemeris=false", "st_hgt.use_anchor_bias=true",
        "st_hgt.use_handover_risk_reward=true", "+st_hgt.anchor_bw_filter=true",
    ]),
]

rows = []
for pol in ("migrate", "reroute"):
    for tag, name, ckpt, ovs in MODELS:
        cfg = load_cont_cfg([
            "experiment.seed=0",
            f"experiment.save_root_dir=care_abl_tmp/cg_hl_{tag}_{pol}",
            "v_sim_setting.num_v_nets=1000",
            "v_sim_setting.arrival_rate.rate=0.16",
            "training.num_train_epochs=0",
            "training.use_cuda=true",
            f"system.sagin_recovery_policy={pol}",
            "logger.backends=[]",
            "recorder.if_save_records=false",
            "recorder.if_temp_save_records=false",
        ] + ovs, constellation="starlink")
        system = DynamicSAGINSystem.from_config(cfg)
        sd = torch.load(ckpt, map_location=system.solver.device, weights_only=False)
        state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
        system.solver.policy.load_state_dict(state)

        sub = []
        for s in SEEDS:
            r = eval_rich(system.solver, system.env, name, "starlink", pol, 1000, s, 0, ckpt)
            r["arrival_rate"] = 0.16
            rows.append(r)
            sub.append(r)
        print(
            f"[Starlink eta=0.16 | {pol:7s} | {name:12s}] "
            f"Surv={np.mean([x['survival']*100 for x in sub]):.2f}+/-{np.std([x['survival']*100 for x in sub]):.2f}% "
            f"LRC={np.mean([x['lrc'] for x in sub]):.3f} LAR={np.mean([x['lar'] for x in sub]):.1f} "
            f"Aff={np.mean([x['affected_events'] for x in sub]):.1f} Drop={np.mean([x['num_dropped'] for x in sub]):.1f} "
            f"Cost={np.mean([x['reconfiguration_cost'] for x in sub]):.1f} "
            f"G/A/S={np.mean([x['ground_utilization'] for x in sub]):.2f}/{np.mean([x['haps_utilization'] for x in sub]):.2f}/{np.mean([x['leo_utilization'] for x in sub]):.3f}",
            flush=True,
        )

with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print(f"Saved {OUT_CSV}", flush=True)
