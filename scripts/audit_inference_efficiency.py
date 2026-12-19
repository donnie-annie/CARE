"""Inference efficiency profiling for FlagVNE-Adapted, PPO-DualGAT-Matched, and CARE
on Starlink-264 (100 VN requests, GPU warmup + 5 repeated trials).
"""
import json
import os
import sys
import time
import numpy as np
import torch
torch.distributions.Distribution.set_default_validate_args(False)
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(REPO, "results", "baseline", "inference_efficiency_audit.json")
sys.path.insert(0, REPO)

from hydra import compose, initialize_config_dir
from virne.utils.config import add_simulation_into_config, generate_run_id
from virne.system import DynamicSAGINSystem
from virne.solver.learning.utils import apply_mask_to_logit

CKPTS = {
    "FlagVNE-Adapted": os.path.join(REPO, "results", "checkpoints", "flag_vne_adapted", "seed_0", "best_model.pkl"),
    "PPO-DualGAT-Matched": os.path.join(REPO, "results", "checkpoints", "b1_dualgat_matched", "best_model.pkl"),
    "CARE": os.path.join(REPO, "results", "checkpoints", "b2_dualgat_enhanced", "best_model.pkl"),
}

OVERRIDES = {
    "FlagVNE-Adapted": ["solver.solver_name=flag_vne_adapted"],
    "PPO-DualGAT-Matched": ["solver.solver_name=ppo_dual_gat+"],
    "CARE": [
        "solver.solver_name=ppo_dual_gat_enhanced",
        "st_hgt.use_ephemeris=true",
        "st_hgt.use_anchor_bias=true",
        "st_hgt.use_handover_risk_reward=true",
        "st_hgt.risk_mode=linear",
        "st_hgt.handover_risk_coef=0.20",
        "st_hgt.use_lifetime_aware_risk=false",
    ],
}


def build_starlink_system(name: str, num_v_nets: int = 100):
    os.chdir(REPO)
    gml = os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "sagin_geant_starlink.gml")
    snap = os.path.join(REPO, "datasets", "sagin", "continuous", "starlink", "snapshots")
    cfg_dir = os.path.join(REPO, "virne", "configs")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="sagin", overrides=[
            "experiment.seed=0",
            f"experiment.save_root_dir=audit_eff_tmp/{name}",
            f"v_sim_setting.num_v_nets={num_v_nets}",
            "training.num_train_epochs=0",
            "training.use_cuda=true",
            "system.sagin_recovery_policy=migrate",
            "system.sagin_allow_wrap=false",
            "logger.backends=[]",
            "recorder.if_save_records=false",
            "recorder.if_temp_save_records=false",
        ] + OVERRIDES[name])
    OmegaConf.set_struct(cfg, False)
    cfg.system.sagin_snapshots_dir = snap
    cfg.p_net_setting.topology.file_path = gml
    cfg.p_net_setting.topology.num_nodes = 264
    cfg.experiment.run_id = generate_run_id()
    add_simulation_into_config(cfg)
    system = DynamicSAGINSystem.from_config(cfg)
    sd = torch.load(CKPTS[name], map_location=system.solver.device, weights_only=False)
    state = sd["policy"] if isinstance(sd, dict) and "policy" in sd else sd
    system.solver.policy.load_state_dict(state)
    system.solver.eval()
    return system


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def inspect_params(policy):
    total = sum(p.numel() for p in policy.parameters())
    top = {}
    for k, m in policy.named_children():
        top[k] = sum(p.numel() for p in m.parameters())
    return total, top


def run_unified_pass(name: str, system, num_v_nets: int = 100):
    """Run one 100-VN pass on Starlink-264 with identical CUDA-synced stage boundaries."""
    env, solver = system.env, system.solver
    policy = solver.policy
    device = solver.device

    counts = {
        "vns": 0, "steps": 0, "actor_calls": 0, "critic_calls": 0,
        "p_enc_calls": 0, "v_enc_calls": 0,
    }
    t_ms = {
        "obs_prep": 0.0,
        "encode": 0.0,
        "decode": 0.0,
        "action_sel": 0.0,
        "env_step": 0.0,
        "total_solve": 0.0,
    }

    inst = env.reset(seed=0)
    while True:
        counts["vns"] += 1
        v_net, p_net = inst["v_net"], inst["p_net"]
        ie = solver.InstanceEnv(p_net, v_net, solver.controller, solver.recorder, solver.counter, solver.logger, solver.config)

        t_vn0 = time.perf_counter()
        if name == "FlagVNE-Adapted":
            obs, _ = ie.reset()
        else:
            obs = ie.get_observation()
        done = False

        while not done:
            counts["steps"] += 1
            if name == "FlagVNE-Adapted" and ie._no_feasible_action:
                t_e0 = time.perf_counter()
                obs, _, term, trunc, _ = ie.step(0)
                t_ms["env_step"] += (time.perf_counter() - t_e0) * 1000.0
                done = term or trunc
                break

            # 1) Feature prep + PyG tensorization + H2D transfer
            t0 = time.perf_counter()
            if name != "FlagVNE-Adapted":
                mask_np = np.expand_dims(ie.generate_action_mask(), axis=0)
            tensor_obs = solver.preprocess_obs(obs, device=device)
            sync()
            t_ms["obs_prep"] += (time.perf_counter() - t0) * 1000.0

            with torch.no_grad():
                if name == "FlagVNE-Adapted":
                    # 2) Graph Encoding (Dual-GCN: p_net_encoder + v_net_encoder)
                    sync()
                    t1 = time.perf_counter()
                    encoded = policy.encode(tensor_obs)
                    sync()
                    t_ms["encode"] += (time.perf_counter() - t1) * 1000.0
                    counts["p_enc_calls"] += 1
                    counts["v_enc_calls"] += 1

                    v_sz = int(tensor_obs["v_net_size"][0].item())
                    p_sz = int(tensor_obs["p_net_size"][0].item())
                    mask_3d = tensor_obs["action_mask"].reshape(1, v_sz, p_sz).permute(0, 2, 1)
                    high_mask = (mask_3d.sum(dim=1) > 0).float()

                    # 3) Decoding (high_policy + low_policy) & 4) Action Selection
                    sync()
                    t2 = time.perf_counter()
                    high_logits = policy.forward(tensor_obs, actor_high=True, encoded=encoded)
                    sync()
                    t_ms["decode"] += (time.perf_counter() - t2) * 1000.0
                    counts["actor_calls"] += 1

                    sync()
                    t3 = time.perf_counter()
                    high_masked = apply_mask_to_logit(high_logits, high_mask)
                    high_action = high_masked.argmax(dim=-1)
                    low_mask = mask_3d[0, :, high_action[0]].unsqueeze(0)
                    sync()
                    t_ms["action_sel"] += (time.perf_counter() - t3) * 1000.0

                    sync()
                    t4 = time.perf_counter()
                    low_logits = policy.forward(tensor_obs, actor_low=True, high_level_action=high_action, encoded=encoded)
                    sync()
                    t_ms["decode"] += (time.perf_counter() - t4) * 1000.0
                    counts["actor_calls"] += 1

                    sync()
                    t5 = time.perf_counter()
                    low_masked = apply_mask_to_logit(low_logits, low_mask)
                    low_action = low_masked.argmax(dim=-1)
                    action = int(v_sz * low_action.item() + high_action.item())
                    sync()
                    t_ms["action_sel"] += (time.perf_counter() - t5) * 1000.0

                elif name == "PPO-DualGAT-Matched":
                    enc = policy.actor.encoder
                    # 2) Graph Encoding (v_net_encoder + p_net_encoder)
                    sync()
                    t1 = time.perf_counter()
                    _, v_g_emb, v_node_dense, _ = enc.v_net_encoder(tensor_obs["v_net"])
                    _, _, p_node_dense, _ = enc.p_net_encoder(tensor_obs["p_net"])
                    sync()
                    t_ms["encode"] += (time.perf_counter() - t1) * 1000.0
                    counts["p_enc_calls"] += 1
                    counts["v_enc_calls"] += 1

                    # 3) Decoding (gather + additive fusion + 2-layer MLP)
                    sync()
                    t2 = time.perf_counter()
                    curr_id = tensor_obs["curr_v_node_id"].unsqueeze(1).unsqueeze(1).long()
                    curr_v = v_node_dense.gather(1, curr_id.expand(v_node_dense.size(0), -1, v_node_dense.size(-1))).squeeze(1)
                    fused = p_node_dense + v_g_emb.unsqueeze(1) + curr_v.unsqueeze(1)
                    logits = enc.lin(fused).squeeze(-1)
                    sync()
                    t_ms["decode"] += (time.perf_counter() - t2) * 1000.0
                    counts["actor_calls"] += 1

                    # 4) Action Masking & Selection
                    sync()
                    t3 = time.perf_counter()
                    cand_logits = apply_mask_to_logit(logits, mask_np)
                    action = int(cand_logits.argmax(-1).item())
                    sync()
                    t_ms["action_sel"] += (time.perf_counter() - t3) * 1000.0

                elif name == "CARE":
                    bb = policy.actor.backbone
                    p_batch, v_batch = tensor_obs["p_net"], tensor_obs["v_net"]
                    curr_v_id = tensor_obs["curr_v_node_id"].long()
                    anchor_feat = tensor_obs["anchor_feat"]

                    # 2) Graph Encoding (3-layer 4-head GAT on p_net + 2-layer 4-head GAT on v_net)
                    sync()
                    t1 = time.perf_counter()
                    from torch_geometric.utils import to_dense_batch
                    _, p_mask = to_dense_batch(p_batch.x, p_batch.batch)
                    p_x_full = torch.cat([p_batch.x, anchor_feat[p_mask]], dim=-1)
                    e_type_oh = F.one_hot(p_batch.edge_type.clamp(0, bb.num_edge_types - 1), num_classes=bb.num_edge_types).float()
                    p_e_full = torch.cat([p_batch.edge_attr, p_batch.edge_rct.unsqueeze(-1), p_batch.edge_delta_ltc.unsqueeze(-1), e_type_oh], dim=-1)
                    px = F.gelu(bb.p_in(p_x_full))
                    for conv, norm in zip(bb.p_convs, bb.p_norms):
                        px = norm(px + F.gelu(conv(px, p_batch.edge_index, edge_attr=p_e_full)))
                    p_dense, _ = to_dense_batch(px, p_batch.batch)
                    v_dense, v_mask = bb.v_encoder(v_batch)
                    sync()
                    t_ms["encode"] += (time.perf_counter() - t1) * 1000.0
                    counts["p_enc_calls"] += 1
                    counts["v_enc_calls"] += 1

                    # 3) Decoding (concat-MLP fusion + actor head)
                    sync()
                    t2 = time.perf_counter()
                    idx = curr_v_id.view(-1, 1, 1).expand(-1, 1, bb.dim)
                    curr_v_emb = v_dense.gather(1, idx).expand_as(p_dense)
                    v_mask_f = v_mask.unsqueeze(-1).float()
                    v_pool = ((v_dense * v_mask_f).sum(dim=1, keepdim=True) / v_mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)).expand_as(p_dense)
                    fused = bb.fuse(torch.cat([p_dense, curr_v_emb, v_pool], dim=-1))
                    logits = policy.actor.head(fused).squeeze(-1)
                    sync()
                    t_ms["decode"] += (time.perf_counter() - t2) * 1000.0
                    counts["actor_calls"] += 1

                    # 4) Action Masking & Selection
                    sync()
                    t3 = time.perf_counter()
                    cand_logits = apply_mask_to_logit(logits, mask_np)
                    action = int(cand_logits.argmax(-1).item())
                    sync()
                    t_ms["action_sel"] += (time.perf_counter() - t3) * 1000.0

            # 5) Env step (place_and_route + next observation generation)
            t_e0 = time.perf_counter()
            step_out = ie.step(action)
            if name == "FlagVNE-Adapted":
                obs, _, term, trunc, _ = step_out
                done = term or trunc
            else:
                obs, _, done = step_out[0], step_out[1], bool(step_out[2])
            t_ms["env_step"] += (time.perf_counter() - t_e0) * 1000.0

        t_ms["total_solve"] += (time.perf_counter() - t_vn0) * 1000.0
        inst, _, env_done, _ = env.step(ie.solution)
        if env_done:
            break

    return counts, t_ms


def run_torch_profiler(name: str, system, n_steps: int = 20):
    """Profile 20 real Starlink-264 neural inference steps with PyTorch Profiler (CPU + CUDA)."""
    env, solver = system.env, system.solver
    policy, device = solver.policy, solver.device
    inst = env.reset(seed=0)
    obs_samples = []
    for _ in range(10):
        ie = solver.InstanceEnv(inst["p_net"], inst["v_net"], solver.controller, solver.recorder, solver.counter, solver.logger, solver.config)
        obs = ie.reset()[0] if name == "FlagVNE-Adapted" else ie.get_observation()
        done = False
        while not done and len(obs_samples) < n_steps:
            to = solver.preprocess_obs(obs, device=device)
            obs_samples.append(to)
            act, _ = solver.select_action(to, sample=False)
            out = ie.step(act)
            obs = out[0]
            done = bool(out[2]) or (bool(out[3]) if len(out) > 4 else False)
        inst, _, env_done, _ = env.step(ie.solution)
        if env_done or len(obs_samples) >= n_steps:
            break

    # Warmup
    with torch.no_grad():
        for to in obs_samples[:5]:
            if name == "FlagVNE-Adapted":
                enc = policy.encode(to)
                hl = policy.forward(to, actor_high=True, encoded=enc)
                policy.forward(to, actor_low=True, high_level_action=hl.argmax(-1), encoded=enc)
            else:
                policy.act(to)
    sync()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
        with torch.no_grad():
            for to in obs_samples:
                if name == "FlagVNE-Adapted":
                    enc = policy.encode(to)
                    hl = policy.forward(to, actor_high=True, encoded=enc)
                    policy.forward(to, actor_low=True, high_level_action=hl.argmax(-1), encoded=enc)
                else:
                    policy.act(to)
        sync()

    avgs = prof.key_averages()
    total_cpu_ms = sum(e.self_cpu_time_total for e in avgs) / 1000.0
    total_cuda_ms = sum(e.self_device_time_total for e in avgs) / 1000.0
    cuda_kernels = sum(e.count for e in avgs if e.self_device_time_total > 0)
    top_ops = sorted(avgs, key=lambda e: e.self_device_time_total + e.self_cpu_time_total, reverse=True)[:8]
    top_summary = [
        {
            "op": e.key,
            "calls_per_step": round(e.count / len(obs_samples), 1),
            "cpu_ms_per_step": round(e.self_cpu_time_total / 1000.0 / len(obs_samples), 4),
            "cuda_ms_per_step": round(e.self_device_time_total / 1000.0 / len(obs_samples), 4),
        }
        for e in top_ops
    ]
    return {
        "n_steps": len(obs_samples),
        "cpu_ms_per_step": round(total_cpu_ms / len(obs_samples), 4),
        "cuda_ms_per_step": round(total_cuda_ms / len(obs_samples), 4),
        "cuda_kernels_per_step": round(cuda_kernels / len(obs_samples), 1),
        "top_ops": top_summary,
    }


def main():
    report = {}
    for name in ("FlagVNE-Adapted", "PPO-DualGAT-Matched", "CARE"):
        print(f"\n==================== AUDITING: {name} ====================", flush=True)
        sys_w = build_starlink_system(name, num_v_nets=10)
        total_p, sub_p = inspect_params(sys_w.solver.policy)
        print(f"  Params: total={total_p:,} | submodules={sub_p}", flush=True)

        # Warmup on 10 VNs
        run_unified_pass(name, sys_w, num_v_nets=10)

        # 5 repeated timed passes on the EXACT SAME 100 Starlink-264 VNs (seed=0)
        sys_100 = build_starlink_system(name, num_v_nets=100)
        trial_metrics = []
        for rep in range(5):
            cnt, tm = run_unified_pass(name, sys_100, num_v_nets=100)
            neural_ms = tm["encode"] + tm["decode"] + tm["action_sel"]
            trial_metrics.append({
                "steps_per_vn": cnt["steps"] / cnt["vns"],
                "actor_calls_per_vn": cnt["actor_calls"] / cnt["vns"],
                "critic_calls_per_vn": cnt["critic_calls"] / cnt["vns"],
                "p_enc_per_vn": cnt["p_enc_calls"] / cnt["vns"],
                "v_enc_per_vn": cnt["v_enc_calls"] / cnt["vns"],
                "encode_per_step_ms": tm["encode"] / max(cnt["steps"], 1),
                "decode_per_step_ms": tm["decode"] / max(cnt["steps"], 1),
                "action_sel_per_step_ms": tm["action_sel"] / max(cnt["steps"], 1),
                "neural_per_step_ms": neural_ms / max(cnt["steps"], 1),
                "encode_per_vn_ms": tm["encode"] / cnt["vns"],
                "decode_per_vn_ms": tm["decode"] / cnt["vns"],
                "action_sel_per_vn_ms": tm["action_sel"] / cnt["vns"],
                "neural_per_vn_ms": neural_ms / cnt["vns"],
                "obs_prep_per_vn_ms": tm["obs_prep"] / cnt["vns"],
                "env_step_per_vn_ms": tm["env_step"] / cnt["vns"],
                "total_solve_per_vn_ms": tm["total_solve"] / cnt["vns"],
            })

        agg = {}
        for k in trial_metrics[0].keys():
            vals = [m[k] for m in trial_metrics]
            agg[k + "_mean"] = round(float(np.mean(vals)), 4)
            agg[k + "_std"] = round(float(np.std(vals)), 4)

        prof_res = run_torch_profiler(name, sys_100, n_steps=20)
        report[name] = {
            "total_params": total_p,
            "submodule_params": sub_p,
            "timing_5trials_100vns": agg,
            "profiler_20steps": prof_res,
        }
        print(
            f"  [5x100 VNs] steps/VN={agg['steps_per_vn_mean']:.2f} | actor/VN={agg['actor_calls_per_vn_mean']:.2f} | "
            f"p_enc/VN={agg['p_enc_per_vn_mean']:.2f} | v_enc/VN={agg['v_enc_per_vn_mean']:.2f} | critic/VN={agg['critic_calls_per_vn_mean']:.2f}",
            flush=True,
        )
        print(
            f"  [PER STEP ] encode={agg['encode_per_step_ms_mean']:.3f}+/-{agg['encode_per_step_ms_std']:.3f}ms | "
            f"decode={agg['decode_per_step_ms_mean']:.3f}ms | act_sel={agg['action_sel_per_step_ms_mean']:.3f}ms | "
            f"TOTAL_NEURAL={agg['neural_per_step_ms_mean']:.3f}+/-{agg['neural_per_step_ms_std']:.3f}ms",
            flush=True,
        )
        print(
            f"  [PER VN   ] encode={agg['encode_per_vn_ms_mean']:.2f}ms | decode={agg['decode_per_vn_ms_mean']:.2f}ms | "
            f"act_sel={agg['action_sel_per_vn_ms_mean']:.2f}ms | TOTAL_NEURAL={agg['neural_per_vn_ms_mean']:.2f}+/-{agg['neural_per_vn_ms_std']:.2f}ms | "
            f"obs_prep={agg['obs_prep_per_vn_ms_mean']:.2f}ms | env_step={agg['env_step_per_vn_ms_mean']:.2f}ms | total_solve={agg['total_solve_per_vn_ms_mean']:.2f}ms",
            flush=True,
        )
        print(
            f"  [PROFILER ] CPU={prof_res['cpu_ms_per_step']:.3f}ms/step | CUDA={prof_res['cuda_ms_per_step']:.3f}ms/step | "
            f"CUDA_kernels={prof_res['cuda_kernels_per_step']:.1f}/step",
            flush=True,
        )
        for op in prof_res["top_ops"][:5]:
            print(f"      op={op['op'][:42]:42s} calls={op['calls_per_step']:5.1f} cpu={op['cpu_ms_per_step']:.3f}ms cuda={op['cuda_ms_per_step']:.3f}ms", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved full audit report to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
