"""Diagnostic analysis of CARE Contact Graph (CG) features:
  1. Edge RCT distribution (mean, std, quantiles, frac(RCT==1.0)) overall & per link_type
  2. Node mean_rct / min_rct distribution per layer (Ground / HAPS / LEO)
  3. Delay Variation (delta_ltc) raw & normalized distribution
  4. Edge-conditioned GATConv & p_in learned weight norms (CG vs Raw vs EdgeType vs Anchor)
  5. Self-loop ratio & PyG GATConv fill_value check
  6. w/o CG ablation switch check on both Actor and Critic
  7. Trained CARE (Full) inference sensitivity (logit L1/KL & argmax flip rate when zeroing CG vs DP vs EdgeType)
"""
import glob
import os
import sys
from collections import defaultdict
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_CKPT = os.path.join(REPO, "results", "checkpoints", "b2_dualgat_enhanced", "best_model.pkl")
sys.path.insert(0, REPO)

from virne.system import DynamicSAGINSystem
from scripts.run_care_ablation import BASE_CARE_OVERRIDES, load_cont_cfg
from virne.solver.learning.reinforcement_learning.st_hgt_solver import STHGTInstanceEnv, obs_as_tensor_for_st_hgt


def stats_arr(a: np.ndarray):
    if a.size == 0:
        return "EMPTY"
    return (
        f"n={a.size:7d} mean={a.mean():.4f} std={a.std():.4f} "
        f"p10={np.percentile(a,10):.3f} p25={np.percentile(a,25):.3f} p50={np.percentile(a,50):.3f} "
        f"p75={np.percentile(a,75):.3f} p90={np.percentile(a,90):.3f} "
        f"frac(==1)={(a>=1.0-1e-6).mean()*100:5.2f}% frac(<1)={(a<1.0-1e-6).mean()*100:5.2f}%"
    )


print("================ [1-3] TOPOLOGY RCT / NODE-RCT / DELTA_LTC ACROSS 350 SNAPSHOTS ================")
for const in ("iridium", "oneweb", "starlink"):
    snap_dir = os.path.join(REPO, "datasets", "sagin", "continuous", const, "snapshots")
    snaps = sorted(glob.glob(os.path.join(snap_dir, "*.gml")))
    # Sample every 5th snapshot (70 snapshots across full 350-slot trajectory) for fast exact stats
    all_rct, all_dltc, by_type_rct, by_type_dltc = [], [], defaultdict(list), defaultdict(list)
    node_mrct, node_minrct = defaultdict(list), defaultdict(list)
    self_loop_ratios = []

    for sp in snaps[::5]:
        G = nx.read_gml(sp, label="id")
        n_nodes = G.number_of_nodes()
        n_edges = G.number_of_edges()
        self_loop_ratios.append(n_nodes / max(2 * n_edges + n_nodes, 1))
        for u, v, d in G.edges(data=True):
            r = float(d.get("rct", 1.0))
            dl = float(d.get("delta_ltc", 0.0))
            lt = str(d.get("link_type", "G2G"))
            all_rct.append(r)
            all_dltc.append(dl)
            by_type_rct[lt].append(r)
            by_type_dltc[lt].append(dl)
        for n, nd in G.nodes(data=True):
            lyr = int(nd.get("layer", 0))
            rcts = [float(G.edges[n, nb].get("rct", 1.0)) for nb in G.neighbors(n)]
            if rcts:
                node_mrct[lyr].append(float(np.mean(rcts)))
                node_minrct[lyr].append(float(min(rcts)))

    all_rct = np.array(all_rct, dtype=np.float32)
    all_dltc = np.array(all_dltc, dtype=np.float32)
    norm_dltc = np.clip(all_dltc / 10.0, -1.0, 1.0)
    print(f"\n--- {const.upper()} (70/350 snapshots, self-loop share={np.mean(self_loop_ratios)*100:.2f}%) ---")
    print(f"  [ALL EDGES RCT ] {stats_arr(all_rct)}")
    for lt in sorted(by_type_rct.keys()):
        print(f"    [{lt:5s} RCT   ] {stats_arr(np.array(by_type_rct[lt], dtype=np.float32))}")
    print(f"  [RAW delta_ltc ] mean={all_dltc.mean():.4f}ms std={all_dltc.std():.4f}ms |abs| p50={np.percentile(np.abs(all_dltc),50):.3f} p90={np.percentile(np.abs(all_dltc),90):.3f} p99={np.percentile(np.abs(all_dltc),99):.3f} max={np.abs(all_dltc).max():.3f} frac(==0)={(np.abs(all_dltc)<1e-6).mean()*100:.2f}%")
    print(f"  [NORM dltc/10  ] mean={norm_dltc.mean():.4f} std={norm_dltc.std():.4f} |abs| p90={np.percentile(np.abs(norm_dltc),90):.4f} p99={np.percentile(np.abs(norm_dltc),99):.4f}")
    for lyr, lname in ((0, "Ground"), (1, "HAPS"), (2, "LEO")):
        mr = np.array(node_mrct[lyr], dtype=np.float32)
        mn = np.array(node_minrct[lyr], dtype=np.float32)
        print(f"  [NODE {lname:6s} mean_rct] mean={mr.mean():.4f} std={mr.std():.4f} frac(==1)={(mr>=1.0-1e-6).mean()*100:5.2f}% | [min_rct] mean={mn.mean():.4f} std={mn.std():.4f} frac(==1)={(mn>=1.0-1e-6).mean()*100:5.2f}%")


print("\n================ [4-6] WEIGHT NORMS, SELF-LOOP & ACTOR/CRITIC AUDIT ================")
sd = torch.load(FULL_CKPT, map_location="cpu", weights_only=False)
state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd

# Check Actor/Critic sharing & inspect weights
actor_keys = [k for k in state.keys() if "actor" in k]
critic_keys = [k for k in state.keys() if "critic" in k]
print(f"Checkpoint keys: total={len(state)}, actor_keys={len(actor_keys)}, critic_keys={len(critic_keys)}")
print(f"Separate backbones? actor.backbone in state={any('actor.backbone' in k for k in state)}, critic.backbone in state={any('critic.backbone' in k for k in state)}")

for prefix in ("actor.backbone", "critic.backbone"):
    w_pin = state[f"{prefix}.p_in.weight"]  # [128, 13]
    col_norms = w_pin.norm(dim=0).numpy()
    names_x = ["cpu", "max_cpu", "cpu_r", "placed", "deg", "sum_bw", "mean_ltc", "mean_rct(CG)", "min_rct(CG)", "anc_margin(DP)", "anc_delay(DP)", "anc_hops(DP)", "anc_feas(DP)"]
    print(f"\n[{prefix}.p_in.weight] per-feature L2 norm:")
    for nm, val in zip(names_x, col_norms):
        print(f"    {nm:16s}: {val:.4f}")
    for li in range(3):
        k_e = f"{prefix}.p_convs.{li}.lin_edge.weight"
        if k_e in state:
            w_e = state[k_e]  # [128, 11]
            en = w_e.norm(dim=0).numpy()
            print(f"  [{prefix}.p_convs.{li}.lin_edge] bw/120={en[0]:.3f} bw_r={en[1]:.3f} ltc={en[2]:.3f} | rct(CG)={en[3]:.3f} dltc(CG)={en[4]:.3f} | etype_mean={en[5:].mean():.3f}")

print("\n================ [7] TRAINED CARE (FULL) INFERENCE SENSITIVITY TEST ================")
cfg = load_cont_cfg([
    "experiment.seed=0", "experiment.save_root_dir=care_abl_tmp/cg_diag",
    "v_sim_setting.num_v_nets=50", "training.num_train_epochs=0", "training.use_cuda=true",
    "system.sagin_recovery_policy=migrate", "logger.backends=[]",
    "recorder.if_save_records=false", "recorder.if_temp_save_records=false",
] + BASE_CARE_OVERRIDES, constellation="starlink")
system = DynamicSAGINSystem.from_config(cfg)
system.solver.policy.load_state_dict(state)
system.solver.eval()
print(f"GATConv[0] add_self_loops={system.solver.policy.actor.backbone.p_convs[0].add_self_loops}, fill_value={system.solver.policy.actor.backbone.p_convs[0].fill_value}")

# Collect 200 real decision states on Starlink-264
obs_list = []
inst = system.env.reset(seed=0)
for _ in range(40):
    ie = STHGTInstanceEnv(inst["p_net"], inst["v_net"], system.env.controller, system.env.recorder, system.env.counter, system.env.logger, cfg)
    o = ie.get_observation()
    done = False
    while not done:
        obs_list.append(o)
        to = obs_as_tensor_for_st_hgt(o, system.solver.device)
        act, _ = system.solver.select_action(to, sample=False)
        out = ie.step(act)
        o, done = out[0], bool(out[2])
    inst, _, env_done, _ = system.env.step(ie.solution)
    if env_done:
        break

print(f"Collected {len(obs_list)} real Starlink decision states.")

def measure_ablation_sensitivity(label, mutate_fn):
    kls, l1s, flips, val_diffs = [], [], [], []
    with torch.no_grad():
        for o in obs_list:
            to0 = obs_as_tensor_for_st_hgt(o, system.solver.device)
            o1 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in o.items()}
            mutate_fn(o1)
            to1 = obs_as_tensor_for_st_hgt(o1, system.solver.device)
            mask = to0["action_mask"]
            l0 = system.solver.policy.act(to0).masked_fill(mask < 0.5, -1e9)
            l1 = system.solver.policy.act(to1).masked_fill(mask < 0.5, -1e9)
            p0 = F.softmax(l0, dim=-1)
            p1 = F.softmax(l1, dim=-1)
            kl = (p0 * (torch.log(p0.clamp(min=1e-9)) - torch.log(p1.clamp(min=1e-9)))).sum().item()
            kls.append(kl)
            valid = mask > 0.5
            if valid.any():
                l1s.append((l0[valid] - l1[valid]).abs().mean().item())
            flips.append(int(l0.argmax().item() != l1.argmax().item()))
            v0 = system.solver.policy.evaluate(to0).item()
            v1 = system.solver.policy.evaluate(to1).item()
            val_diffs.append(abs(v0 - v1))
    print(f"  Zero [{label:14s}]: argmax_flip={np.mean(flips)*100:5.2f}% | KL={np.mean(kls):.4f} | logit_L1={np.mean(l1s):.4f} | critic_dV={np.mean(val_diffs):.4f}")

def mut_cg(o):
    o["p_net_x"][:, 7:9] = 0.0
    o["p_net_edge_rct"][:] = 0.0
    o["p_net_edge_delta_ltc"][:] = 0.0

def mut_rct_only(o):
    o["p_net_x"][:, 7:9] = 0.0
    o["p_net_edge_rct"][:] = 0.0

def mut_dltc_only(o):
    o["p_net_edge_delta_ltc"][:] = 0.0

def mut_dp(o):
    o["anchor_feat"][:] = 0.0

def mut_etype(o):
    o["p_net_edge_type"][:] = 0

measure_ablation_sensitivity("CG (all)", mut_cg)
measure_ablation_sensitivity("CG (RCT only)", mut_rct_only)
measure_ablation_sensitivity("CG (dltc only)", mut_dltc_only)
measure_ablation_sensitivity("DP (Anchor)", mut_dp)
measure_ablation_sensitivity("Edge-Type", mut_etype)
