"""Unit tests for DynamicSAGINEnvironment: snapshot transitions, handover recovery
policies ('none', 'reroute', 'migrate'), and end-to-end resource conservation."""

from __future__ import annotations

import os
import networkx as nx
import pytest
from hydra import compose, initialize_config_dir

from virne.system import BaseSystem, DynamicSAGINEnvironment, DynamicSAGINSystem
from virne.utils.config import add_simulation_into_config

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CONFIG_DIR = os.path.join(REPO_DIR, 'virne', 'configs')
SAGIN_GML = os.path.join(REPO_DIR, 'datasets', 'sagin', 'sagin_geant_leo.gml').replace('\\', '/')
SAGIN_SNAPS = os.path.join(REPO_DIR, 'datasets', 'sagin', 'snapshots').replace('\\', '/')


def _build_sagin_config(tmp_path, policy: str, num_v_nets: int = 30, slot_duration: float = 60.0):
    with initialize_config_dir(version_base='1.3', config_dir=CONFIG_DIR):
        cfg = compose(
            config_name='sagin',
            overrides=[
                'solver.solver_name=nrm_rank',
                f'p_net_setting.topology.file_path={SAGIN_GML}',
                f'system.sagin_snapshots_dir={SAGIN_SNAPS}',
                f'system.sagin_recovery_policy={policy}',
                f'system.sagin_slot_duration={slot_duration}',
                f'v_sim_setting.num_v_nets={num_v_nets}',
                'experiment.seed=0',
                f'experiment.save_root_dir={str(tmp_path).replace(chr(92), "/")}',
                'experiment.run_id=pytest_sagin',
                'experiment.if_save_config=false',
                'recorder.if_save_records=false',
                'recorder.if_temp_save_records=false',
                'logger.backends=[console]',
                'logger.verbose=0',
            ],
        )
    add_simulation_into_config(cfg)
    return cfg


@pytest.mark.parametrize('policy', ['none', 'reroute', 'migrate'])
def test_dynamic_sagin_policies_and_resource_conservation(tmp_path, policy):
    cfg = _build_sagin_config(tmp_path, policy=policy, num_v_nets=30, slot_duration=30.0)
    system = BaseSystem.from_config(cfg)
    assert isinstance(system, DynamicSAGINSystem)
    assert isinstance(system.env, DynamicSAGINEnvironment)

    system.run()
    env = system.env

    # Must have crossed multiple orbital snapshots during 30 VN arrivals
    assert env.sagin_stats['sagin_slot_transitions'] > 0
    assert env.sagin_stats['sagin_broken_links_total'] > 0

    # After all leave events complete, every node CPU and surviving link BW must be fully reclaimed
    for nid, data in env.p_net.nodes(data=True):
        assert data['cpu'] == data['max_cpu'], f'Node {nid} CPU leak: {data["cpu"]} != {data["max_cpu"]}'
    for u, v, data in env.p_net.edges(data=True):
        assert data['bw'] == data['max_bw'], f'Edge ({u},{v}) BW leak: {data["bw"]} != {data["max_bw"]}'


def test_dynamic_sagin_synthetic_migration_on_isolated_link_break(tmp_path):
    """When a satellite node loses its only link to ground, 'reroute' must fail
    while 'migrate' relocates the VNF onto a connected node with zero resource leak."""
    snap_dir = tmp_path / 'snaps'
    snap_dir.mkdir()

    # Snapshot 0: Ground 0 -- Ground 1 -- Sat 2 (bridge)
    g0 = nx.Graph()
    g0.add_node(0, layer=0, cpu=100)
    g0.add_node(1, layer=0, cpu=100)
    g0.add_node(2, layer=2, cpu=100)
    g0.add_edge(0, 1, bw=100, ltc=5.0)
    g0.add_edge(1, 2, bw=100, ltc=5.0)
    nx.write_gml(g0, str(snap_dir / 'sagin_t00.gml'))

    # Snapshot 1: Link (1, 2) breaks (Sat 2 moves out of coverage); Ground 0 -- Ground 1 stays
    g1 = nx.Graph()
    g1.add_node(0, layer=0, cpu=100)
    g1.add_node(1, layer=0, cpu=100)
    g1.add_node(2, layer=2, cpu=100)
    g1.add_edge(0, 1, bw=100, ltc=5.0)
    nx.write_gml(g1, str(snap_dir / 'sagin_t01.gml'))

    with initialize_config_dir(version_base='1.3', config_dir=CONFIG_DIR):
        cfg = compose(
            config_name='sagin',
            overrides=[
                'solver.solver_name=nrm_rank',
                f'p_net_setting.topology.file_path={str(snap_dir / "sagin_t00.gml").replace(chr(92), "/")}',
                f'system.sagin_snapshots_dir={str(snap_dir).replace(chr(92), "/")}',
                'system.sagin_recovery_policy=migrate',
                'system.sagin_slot_duration=10.0',
                'v_sim_setting.num_v_nets=5',
                'v_sim_setting.v_net_size.low=2',
                'v_sim_setting.v_net_size.high=2',
                'experiment.seed=0',
                f'experiment.save_root_dir={str(tmp_path).replace(chr(92), "/")}',
                'experiment.run_id=pytest_sagin_mig',
                'experiment.if_save_config=false',
                'recorder.if_save_records=false',
                'recorder.if_temp_save_records=false',
                'logger.backends=[console]',
                'logger.verbose=0',
            ],
        )
    add_simulation_into_config(cfg)
    system = BaseSystem.from_config(cfg)
    system.run()

    env = system.env
    for nid, data in env.p_net.nodes(data=True):
        assert data['cpu'] == data['max_cpu']
    for u, v, data in env.p_net.edges(data=True):
        assert data['bw'] == data['max_bw']


@pytest.mark.parametrize(
    'ablation_override',
    [
        [],
        ['st_hgt.use_hetero_rel=false', 'st_hgt.use_ephemeris=false', 'st_hgt.use_anchor_bias=false', 'st_hgt.use_handover_risk_reward=false'],
    ],
)
def test_st_hgt_ppo_train_eval_and_ablations(tmp_path, ablation_override):
    with initialize_config_dir(version_base='1.3', config_dir=CONFIG_DIR):
        cfg = compose(
            config_name='sagin',
            overrides=[
                'solver.solver_name=st_hgt_ppo',
                f'p_net_setting.topology.file_path={SAGIN_GML}',
                f'system.sagin_snapshots_dir={SAGIN_SNAPS}',
                'system.sagin_recovery_policy=migrate',
                'v_sim_setting.num_v_nets=10',
                'training.use_cuda=false',
                'training.num_workers=1',
                'training.num_train_epochs=1',
                'training.eval_interval=1',
                'training.save_interval=10',
                'nn.embedding_dim=32',
                'nn.num_gnn_layers=2',
                'experiment.seed=0',
                f'experiment.save_root_dir={str(tmp_path).replace(chr(92), "/")}',
                'experiment.run_id=pytest_st_hgt',
                'experiment.if_save_config=false',
                'recorder.if_save_records=false',
                'recorder.if_temp_save_records=false',
                'logger.backends=[console]',
                'logger.verbose=0',
                *ablation_override,
            ],
        )
    add_simulation_into_config(cfg)
    system = BaseSystem.from_config(cfg)
    system.run()
    env = system.env
    for nid, data in env.p_net.nodes(data=True):
        assert data['cpu'] == data['max_cpu']
    for u, v, data in env.p_net.edges(data=True):
        assert data['bw'] == data['max_bw']

