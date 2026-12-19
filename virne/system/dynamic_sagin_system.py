"""Dynamic Space-Air-Ground Integrated Network (SAGIN) environment and system.

Extends Virne's ``SolutionStepEnvironment`` and ``OnlineSystem`` with:
  1. Time-slotted physical topology transitions driven by pre-computed SGP4
     orbital snapshots (``sagin_t00.gml``, ``sagin_t01.gml``, ...).
  2. Real-time detection of affected in-service virtual networks upon satellite
     handover (broken S2A/S2G links or end-to-end path latency violations).
  3. Three configurable handover recovery policies:
     - ``none``: No recovery; affected VNs are immediately dropped.
     - ``reroute``: Link-level k-shortest re-routing between existing endpoints.
     - ``migrate``: Link re-routing first, falling back to VNF node migration
       for unrecoverable virtual links.
  4. Full resource-accounting safety (transactional rollback on failed recovery
     and double-release prevention when dropped VNs later reach leave events).
"""

from __future__ import annotations

import copy
import glob
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import networkx as nx

from virne.core.environment import SolutionStepEnvironment
from virne.core.solution import Solution
from virne.system.base_system import OnlineSystem
from virne.utils import path_to_links


def _canon_edge(u: int, v: int) -> Tuple[int, int]:
    return (u, v) if u <= v else (v, u)


class DynamicSAGINEnvironment(SolutionStepEnvironment):
    """Online VNE environment with time-varying SAGIN topology & handover recovery."""

    def __init__(
        self,
        p_net,
        v_net_simulator,
        controller,
        recorder,
        counter,
        logger,
        config,
        **kwargs,
    ):
        super().__init__(
            p_net, v_net_simulator, controller, recorder, counter, logger, config, **kwargs
        )
        sys_cfg = config.system
        self.snapshots_dir: str = str(sys_cfg.get('sagin_snapshots_dir', ''))
        self.slot_duration: float = float(sys_cfg.get('sagin_slot_duration', 60.0))
        self.recovery_policy: str = str(sys_cfg.get('sagin_recovery_policy', 'migrate')).lower()
        if self.recovery_policy not in {'none', 'reroute', 'migrate'}:
            raise ValueError(
                f"Unsupported sagin_recovery_policy '{self.recovery_policy}'. "
                "Expected one of: 'none', 'reroute', 'migrate'."
            )
        self.check_latency_on_handover: bool = bool(
            sys_cfg.get('sagin_check_latency_on_handover', True)
        )
        self.allow_wrap: bool = bool(sys_cfg.get('sagin_allow_wrap', True))
        self.k_shortest: int = int(config.solver.get('k_shortest', 10))
        self.snapshots: List[nx.Graph] = self._load_snapshots(self.snapshots_dir)
        self.curr_slot: int = 0
        self.curr_abs_slot: int = 0
        self.active_v_nets: Dict[int, Any] = {}
        self.dropped_v_nets: Set[int] = set()
        self._init_sagin_stats()

    @staticmethod
    def _load_snapshots(snapshots_dir: str) -> List[nx.Graph]:
        if not snapshots_dir or not os.path.isdir(snapshots_dir):
            raise FileNotFoundError(
                f"SAGIN snapshots directory not found: '{snapshots_dir}'. "
                "Run datasets/sagin/build_sagin_scenario.py first."
            )
        files = sorted(glob.glob(os.path.join(snapshots_dir, '*.gml')))
        if not files:
            raise FileNotFoundError(f"No .gml snapshot files found in '{snapshots_dir}'.")
        return [nx.read_gml(f, label='id') for f in files]

    def _init_sagin_stats(self) -> None:
        self.sagin_stats: Dict[str, Any] = {
            'sagin_recovery_policy': self.recovery_policy,
            'sagin_slot_duration': self.slot_duration,
            'sagin_num_snapshots': len(self.snapshots),
            'sagin_slot_transitions': 0,
            'sagin_broken_links_total': 0,
            'sagin_added_links_total': 0,
            'sagin_affected_vns': 0,
            'sagin_reroute_success': 0,
            'sagin_migration_success': 0,
            'sagin_dropped_vns': 0,
            'sagin_migrated_nodes_total': 0,
            'sagin_migration_cost': 0.0,
        }

    def reset(self, seed: Optional[int] = None):
        obs = super().reset(seed=seed)
        self.curr_slot = 0
        self.curr_abs_slot = 0
        self.active_v_nets = {}
        self.dropped_v_nets = set()
        self._init_sagin_stats()
        return obs

    def step(self, solution: Solution):
        obs, reward, done, info = super().step(solution)
        # Track newly admitted VNs (step() already called count_and_add_record & transit_obs,
        # so we check the arrival record of the VN that was just processed).
        return obs, reward, done, info

    def _deploy_solution_transactionally(self) -> None:
        super()._deploy_solution_transactionally()
        # Register VN as active only after transactional deployment succeeds.
        self.active_v_nets[self.v_net.id] = self.v_net

    def release(self) -> Dict[str, Any]:
        """Release VN resources on natural leave; skip double-release if dropped earlier."""
        v_net_id = self.v_net.id
        self.active_v_nets.pop(v_net_id, None)
        deployment_record = self.recorder.get_record(v_net_id=v_net_id)
        if v_net_id not in self.dropped_v_nets:
            self.controller.release(self.v_net, self.p_net, deployment_record)
        for field_name in vars(self.solution):
            if field_name in deployment_record:
                self.solution[field_name] = copy.deepcopy(deployment_record[field_name])
        self.solution['description'] = (
            'Leave Event (Previously Dropped)'
            if v_net_id in self.dropped_v_nets
            else 'Leave Event'
        )
        record = self.count_and_add_record()
        return record

    def transit_obs(self) -> bool:
        """Advance event clock, applying orbital topology transitions as time crosses slots."""
        while True:
            next_event_id = self.curr_event_pos + 1
            if next_event_id > self.v_net_simulator.num_events - 1:
                self.summary_records()
                return True
            self.ready(next_event_id)
            self._sync_topology_to_time(float(self.curr_event['time']))
            if self.curr_event['type'] == 0:
                self.release()
            else:
                return False

    def summary_records(
        self,
        extra_summary_info: Dict[str, Any] = {},
        summary_file_name: Optional[str] = None,
        record_file_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        merged = dict(extra_summary_info)
        stats = dict(self.sagin_stats)
        affected = stats['sagin_affected_vns']
        recovered = stats['sagin_reroute_success'] + stats['sagin_migration_success']
        stats['sagin_handover_recovery_rate'] = (
            round(recovered / affected, 4) if affected > 0 else 1.0
        )
        v_net_count = max(int(self.recorder.state.get('v_net_count', 0)), 1)
        success_count = int(self.recorder.state.get('success_count', 0))
        dropped = int(stats['sagin_dropped_vns'])
        stats['sagin_survival_rate'] = round(max(success_count - dropped, 0) / v_net_count, 4)
        stats['sagin_migration_cost'] = round(float(stats['sagin_migration_cost']), 2)
        merged.update(stats)
        return super().summary_records(
            extra_summary_info=merged,
            summary_file_name=summary_file_name,
            record_file_name=record_file_name,
        )

    # ------------------------------------------------------------------
    # Dynamic Topology & Handover / Migration Engine
    # ------------------------------------------------------------------

    def _sync_topology_to_time(self, sim_time: float) -> None:
        if len(self.snapshots) <= 1 or self.slot_duration <= 0:
            return
        target_abs_slot = int(sim_time // self.slot_duration)
        if target_abs_slot <= self.curr_abs_slot:
            return
        for abs_s in range(self.curr_abs_slot + 1, target_abs_slot + 1):
            if not self.allow_wrap and abs_s >= len(self.snapshots):
                raise IndexError(
                    f"Continuous SAGIN simulation reached slot {abs_s} (t={sim_time:.1f}s) "
                    f">= available snapshots ({len(self.snapshots)}). Generate more continuous snapshots."
                )
            snap_idx = abs_s % len(self.snapshots)
            self._apply_topology_snapshot(snap_idx)
            self.curr_abs_slot = abs_s

    def _apply_topology_snapshot(self, target_slot: int) -> None:
        G_next = self.snapshots[target_slot]
        old_edges = {_canon_edge(u, v) for u, v in self.p_net.edges()}
        new_edges = {_canon_edge(u, v) for u, v in G_next.edges()}

        broken_edges = old_edges - new_edges
        added_edges = new_edges - old_edges
        common_edges = old_edges & new_edges

        # 1. Remove broken physical links
        for u, v in broken_edges:
            if self.p_net.has_edge(u, v):
                self.p_net.remove_edge(u, v)

        # 2. Update propagation latency & ephemeris metadata on persisting links (preserve remaining bw!)
        for u, v in common_edges:
            next_data = G_next.edges[u, v]
            for key in ('ltc', 'elev_deg', 'rct', 'delta_ltc'):
                if key in next_data:
                    self.p_net.edges[u, v][key] = float(next_data[key])

        # 3. Add newly established S2A/S2G links with full fresh capacity
        for u, v in added_edges:
            edge_data = copy.deepcopy(dict(G_next.edges[u, v]))
            if 'bw' in edge_data and 'max_bw' not in edge_data:
                edge_data['max_bw'] = edge_data['bw']
            self.p_net.add_edge(u, v, **edge_data)

        # Refresh total initial link capacity so utilization remains accurately scaled
        total_max_bw = sum(
            float(d.get('max_bw', d.get('bw', 0.0))) for _, _, d in self.p_net.edges(data=True)
        )
        if total_max_bw > 0:
            self.recorder.init_p_net_info['p_net_link_available_resource'] = total_max_bw
            self.recorder.init_p_net_info['p_net_available_resource'] = (
                self.recorder.init_p_net_info['p_net_node_available_resource'] + total_max_bw
            )

        self.curr_slot = target_slot
        self.sagin_stats['sagin_slot_transitions'] += 1
        self.sagin_stats['sagin_broken_links_total'] += len(broken_edges)
        self.sagin_stats['sagin_added_links_total'] += len(added_edges)

        # 4. Detect & recover affected in-service VNs
        for v_net_id in list(self.active_v_nets.keys()):
            if v_net_id in self.dropped_v_nets:
                continue
            v_net = self.active_v_nets[v_net_id]
            record_pos = self.recorder.v_net_event_dict.get(v_net_id)
            if record_pos is None:
                continue
            record = self.recorder.memory[record_pos]
            if not record.get('result', False):
                continue

            affected_v_links = self._find_affected_v_links(v_net, record, broken_edges)
            if not affected_v_links:
                continue

            self.sagin_stats['sagin_affected_vns'] += 1
            self._handle_affected_vn(v_net, record, affected_v_links)

        # Keep rollback snapshot in sync with post-handover physical network state
        self.p_net_backup = copy.deepcopy(self.p_net)

    def _find_affected_v_links(
        self, v_net, record: Dict[str, Any], broken_edges: Set[Tuple[int, int]]
    ) -> List[Tuple[int, int]]:
        affected = []
        link_paths = record.get('link_paths', {})
        for v_link, p_links in link_paths.items():
            broken = any(
                _canon_edge(e[0], e[1]) in broken_edges or not self.p_net.has_edge(e[0], e[1])
                for e in p_links
            )
            if broken:
                affected.append(v_link)
                continue
            if self.check_latency_on_handover and 'ltc' in v_net.links[v_link]:
                max_ltc = float(v_net.links[v_link]['ltc'])
                curr_ltc = sum(float(self.p_net.edges[e]['ltc']) for e in p_links)
                if curr_ltc > max_ltc + 1e-6:
                    affected.append(v_link)
        return affected

    def _handle_affected_vn(
        self,
        v_net,
        record: Dict[str, Any],
        affected_v_links: List[Tuple[int, int]],
    ) -> None:
        if self.recovery_policy == 'none':
            self._drop_vn(v_net, record)
            return

        # Step A: Attempt pure link re-routing first (zero VNF state transfer)
        if self._try_reroute_v_links(v_net, record, affected_v_links):
            self.sagin_stats['sagin_reroute_success'] += 1
            return

        # Step B: Fall back to VNF node migration if enabled
        if self.recovery_policy == 'migrate':
            if self._try_migrate_vn(v_net, record, affected_v_links):
                self.sagin_stats['sagin_migration_success'] += 1
                return

        # Step C: Unrecoverable -> drop VN and free remaining resources
        self._drop_vn(v_net, record)

    def _release_v_link_safe(self, v_link: Tuple[int, int], record: Dict[str, Any]) -> None:
        """Release bandwidth on surviving physical edges of a single virtual link."""
        p_links = record['link_paths'].get(v_link, [])
        for p_link in p_links:
            used = record['link_paths_info'].pop((v_link, p_link), None)
            if used is not None and self.p_net.has_edge(p_link[0], p_link[1]):
                self.controller.resource_updator.update_link_resources(
                    self.p_net, p_link, used, operator='+'
                )
        record['link_paths'].pop(v_link, None)

    def _try_reroute_v_links(
        self,
        v_net,
        record: Dict[str, Any],
        affected_v_links: List[Tuple[int, int]],
    ) -> bool:
        p_net_snap = copy.deepcopy(self.p_net)
        record_snap = copy.deepcopy(record)
        try:
            # Release surviving bandwidth of all affected v_links first
            for v_link in affected_v_links:
                self._release_v_link_safe(v_link, record)

            temp_sol = Solution.from_v_net(v_net)
            temp_sol['node_slots'] = copy.deepcopy(record['node_slots'])
            temp_sol['node_slots_info'] = copy.deepcopy(record['node_slots_info'])
            temp_sol['link_paths'] = copy.deepcopy(record['link_paths'])
            temp_sol['link_paths_info'] = copy.deepcopy(record['link_paths_info'])

            reroute_bw_cost = 0.0
            for v_link in affected_v_links:
                p_src = record['node_slots'][v_link[0]]
                p_dst = record['node_slots'][v_link[1]]
                ok, _ = self.controller.link_mapper.route(
                    v_net,
                    self.p_net,
                    v_link,
                    (p_src, p_dst),
                    temp_sol,
                    shortest_method='k_shortest',
                    k=self.k_shortest,
                )
                if not ok:
                    raise RuntimeError('reroute_failed')
                reroute_bw_cost += float(v_net.links[v_link].get('bw', 0.0))

            # Commit updated link paths into recorder memory
            record['link_paths'] = temp_sol['link_paths']
            record['link_paths_info'] = temp_sol['link_paths_info']
            self.sagin_stats['sagin_migration_cost'] += reroute_bw_cost
            return True
        except Exception:
            self.p_net = p_net_snap
            record.clear()
            record.update(record_snap)
            return False

    def _try_migrate_vn(
        self,
        v_net,
        record: Dict[str, Any],
        affected_v_links: List[Tuple[int, int]],
    ) -> bool:
        """Migrate VNF node(s) incident to affected links onto feasible physical nodes."""
        p_net_snap = copy.deepcopy(self.p_net)
        record_snap = copy.deepcopy(record)
        p_map_snap = copy.deepcopy(self.recorder.p_net_nodes_for_v_net_dict)

        # Rank candidate virtual nodes to migrate: those incident to the most affected links,
        # preferring higher-layer (space/air) endpoints that suffer frequent handovers.
        incident_counts: Dict[int, int] = {}
        for u, v in affected_v_links:
            incident_counts[u] = incident_counts.get(u, 0) + 1
            incident_counts[v] = incident_counts.get(v, 0) + 1
        candidate_v_nodes = sorted(
            incident_counts.keys(),
            key=lambda vn: (
                incident_counts[vn],
                int(self.p_net.nodes[record['node_slots'][vn]].get('layer', 0)),
            ),
            reverse=True,
        )

        # Try migrating a single VNF endpoint first (minimal state transfer)
        for v_node in candidate_v_nodes:
            if self._migrate_single_v_node(v_net, record, v_node, affected_v_links):
                return True
            # Restore before trying next candidate v_node
            self.p_net = copy.deepcopy(p_net_snap)
            record.clear()
            record.update(copy.deepcopy(record_snap))
            self.recorder.p_net_nodes_for_v_net_dict = copy.deepcopy(p_map_snap)

        return False

    def _migrate_single_v_node(
        self,
        v_net,
        record: Dict[str, Any],
        v_node: int,
        affected_v_links: List[Tuple[int, int]],
    ) -> bool:
        old_p_node = record['node_slots'][v_node]
        used_p_nodes = set(record['node_slots'].values())

        # All virtual links incident to v_node + any remaining affected v_links
        incident_v_links = [
            vl for vl in list(record['link_paths'].keys()) if v_node in vl
        ]
        to_route = list(dict.fromkeys(incident_v_links + list(affected_v_links)))

        # Release old node CPU and all links that will be re-routed
        old_node_res = record['node_slots_info'].pop((v_node, old_p_node), None)
        if old_node_res is not None:
            self.controller.resource_updator.update_node_resources(
                self.p_net, old_p_node, old_node_res, operator='+'
            )
        for vl in to_route:
            self._release_v_link_safe(vl, record)

        # Find feasible target physical nodes (enough CPU, not used by this VN)
        v_cpu = float(v_net.nodes[v_node].get('cpu', 0.0))
        candidates = [
            p_id
            for p_id in self.p_net.nodes()
            if p_id not in used_p_nodes and float(self.p_net.nodes[p_id].get('cpu', 0.0)) >= v_cpu
        ]
        # Prefer lower-layer (ground/air) stable nodes with high degree & remaining CPU
        candidates.sort(
            key=lambda p_id: (
                -int(self.p_net.nodes[p_id].get('layer', 0)),
                self.p_net.degree(p_id),
                float(self.p_net.nodes[p_id].get('cpu', 0.0)),
            ),
            reverse=True,
        )

        base_p_net = copy.deepcopy(self.p_net)
        base_record = copy.deepcopy(record)

        for new_p_node in candidates[:25]:
            try:
                temp_sol = Solution.from_v_net(v_net)
                temp_sol['node_slots'] = copy.deepcopy(record['node_slots'])
                temp_sol['node_slots'].pop(v_node, None)
                temp_sol['node_slots_info'] = copy.deepcopy(record['node_slots_info'])
                temp_sol['link_paths'] = copy.deepcopy(record['link_paths'])
                temp_sol['link_paths_info'] = copy.deepcopy(record['link_paths_info'])

                ok_place, _ = self.controller.node_mapper.place(
                    v_net, self.p_net, v_node, new_p_node, temp_sol
                )
                if not ok_place:
                    raise RuntimeError('place_failed')

                for vl in to_route:
                    p_src = temp_sol['node_slots'][vl[0]]
                    p_dst = temp_sol['node_slots'][vl[1]]
                    ok_route, _ = self.controller.link_mapper.route(
                        v_net,
                        self.p_net,
                        vl,
                        (p_src, p_dst),
                        temp_sol,
                        shortest_method='k_shortest',
                        k=self.k_shortest,
                    )
                    if not ok_route:
                        raise RuntimeError('route_failed')

                # Commit migration
                record['node_slots'] = temp_sol['node_slots']
                record['node_slots_info'] = temp_sol['node_slots_info']
                record['link_paths'] = temp_sol['link_paths']
                record['link_paths_info'] = temp_sol['link_paths_info']

                v_net_id = v_net.id
                if v_net_id in self.recorder.p_net_nodes_for_v_net_dict[old_p_node]:
                    self.recorder.p_net_nodes_for_v_net_dict[old_p_node].remove(v_net_id)
                self.recorder.p_net_nodes_for_v_net_dict[new_p_node].append(v_net_id)

                migrated_bw = sum(float(v_net.links[vl].get('bw', 0.0)) for vl in to_route)
                self.sagin_stats['sagin_migrated_nodes_total'] += 1
                self.sagin_stats['sagin_migration_cost'] += v_cpu + migrated_bw
                return True
            except Exception:
                self.p_net = copy.deepcopy(base_p_net)
                record.clear()
                record.update(copy.deepcopy(base_record))

        return False

    def _drop_vn(self, v_net, record: Dict[str, Any]) -> None:
        """Drop an unrecoverable in-service VN and safely reclaim its remaining resources."""
        for v_node_id, p_node_id in record['node_slots'].items():
            used_node = record['node_slots_info'].get((v_node_id, p_node_id))
            if used_node is not None:
                self.controller.resource_updator.update_node_resources(
                    self.p_net, p_node_id, used_node, operator='+'
                )
        for v_link, p_links in record['link_paths'].items():
            for p_link in p_links:
                used_link = record['link_paths_info'].get((v_link, p_link))
                if used_link is not None and self.p_net.has_edge(p_link[0], p_link[1]):
                    self.controller.resource_updator.update_link_resources(
                        self.p_net, p_link, used_link, operator='+'
                    )
        self.active_v_nets.pop(v_net.id, None)
        self.dropped_v_nets.add(v_net.id)
        self.sagin_stats['sagin_dropped_vns'] += 1
        # Deduct unserved time-revenue for prematurely dropped VNs so LAR reflects actual served time
        curr_t = float(self.curr_event['time']) if getattr(self, 'curr_event', None) is not None else 0.0
        arr_t = float(getattr(v_net, 'arrival_time', 0.0))
        full_lt = float(getattr(v_net, 'lifetime', 0.0))
        unserved_lt = max(0.0, (arr_t + full_lt) - curr_t)
        v_rev = float(record.get('v_net_revenue', 0.0))
        v_cost = float(record.get('v_net_cost', 0.0))
        if unserved_lt > 0.0 and v_rev > 0.0:
            deduct_rev = v_rev * unserved_lt
            deduct_cost = v_cost * unserved_lt
            self.recorder.state['total_time_revenue'] = max(
                0.0, float(self.recorder.state.get('total_time_revenue', 0.0)) - deduct_rev
            )
            self.recorder.state['total_time_cost'] = max(
                0.0, float(self.recorder.state.get('total_time_cost', 0.0)) - deduct_cost
            )
            self.sagin_stats['sagin_unserved_time_revenue_deducted'] = (
                float(self.sagin_stats.get('sagin_unserved_time_revenue_deducted', 0.0)) + deduct_rev
            )


class DynamicSAGINSystem(OnlineSystem):
    """Online network system paired with ``DynamicSAGINEnvironment``."""

    def __init__(self, env, solver, logger, counter, controller, recorder, config):
        super().__init__(env, solver, logger, counter, controller, recorder, config)
