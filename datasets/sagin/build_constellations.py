"""Build OneWeb-176 (1200 km) and Starlink-264 (550 km) dynamic SAGIN scenarios
reusing the exact WGS-84 / SGP4 / GEANT / HAPS physics from build_sagin_scenario.py.

Constellations:
  - OneWeb-176 (Walker-Star): 8 planes x 16 sats = 128 LEO @ 1200 km, 87.9 deg
    -> 40 Ground + 8 Air + 128 Space = 176 nodes, 20 snapshots (60s step)
  - Starlink-264 (Walker-Delta): 12 planes x 18 sats = 216 LEO @ 550 km, 53.0 deg
    -> 40 Ground + 8 Air + 216 Space = 264 nodes, 20 snapshots (60s step)
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np
from sgp4.api import Satrec, jday
from sklearn.cluster import KMeans

from build_sagin_scenario import (
    C_FIBER_KM_MS,
    C_VACUUM_KM_MS,
    GEANT_GML,
    MISSING_GEANT_COORDS,
    MU_EARTH,
    OUT_DIR,
    R_EARTH_KM,
    ecef_to_geodetic,
    elevation_angle_deg,
    geodetic_to_ecef,
    teme_to_ecef,
    tle_checksum,
)


def generate_walker_tle(
    tle_path: str,
    prefix: str,
    num_planes: int,
    sats_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    raan_span_deg: float = 360.0,
    epoch_year: int = 26,
    epoch_day: float = 1.0,
) -> list[tuple[str, str, str, int, int]]:
    a_km = R_EARTH_KM + altitude_km
    period_s = 2.0 * math.pi * math.sqrt((a_km ** 3) / MU_EARTH)
    mean_motion_rev_day = 86400.0 / period_s

    entries, lines_out = [], []
    sat_num = 60001
    for p in range(num_planes):
        raan_deg = (p * raan_span_deg / num_planes) % 360.0
        phase_offset = (p % 2) * (180.0 / sats_per_plane)
        for s in range(sats_per_plane):
            ma_deg = (s * 360.0 / sats_per_plane + phase_offset) % 360.0
            name = f'{prefix}-P{p:02d}S{s:02d}'
            l1_body = (
                f'1 {sat_num:05d}U 26001A   {epoch_year:02d}{epoch_day:012.8f} '
                f' .00000000  00000-0  00000-0 0  999'
            )
            l1 = f'{l1_body}{tle_checksum(l1_body)}'
            l2_body = (
                f'2 {sat_num:05d} {inclination_deg:8.4f} {raan_deg:8.4f} '
                f'0001000 000.0000 {ma_deg:8.4f} {mean_motion_rev_day:11.8f}00001'
            )
            l2 = f'{l2_body}{tle_checksum(l2_body)}'
            entries.append((name, l1, l2, p, s))
            lines_out.extend([name, l1, l2])
            sat_num += 1
    with open(tle_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines_out) + '\n')
    return entries


def build_constellation(
    key: str,
    prefix: str,
    num_planes: int,
    sats_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    raan_span_deg: float,
    wrap_interplane: bool,
    min_elevation_deg: float = 15.0,
    num_snapshots: int = 20,
    step_seconds: int = 60,
    seed: int = 0,
) -> dict:
    sub_dir = os.path.join(OUT_DIR, key)
    snap_dir = os.path.join(sub_dir, 'snapshots')
    os.makedirs(snap_dir, exist_ok=True)
    tle_path = os.path.join(sub_dir, f'{key}_walker.tle')
    default_gml = os.path.join(sub_dir, f'sagin_geant_{key}.gml')

    rng = np.random.default_rng(seed)

    # 1. Ground (GEANT 40 nodes)
    geant = nx.read_gml(GEANT_GML, label='id')
    ground_nodes = {}
    for nid, data in sorted(geant.nodes(data=True)):
        if nid in MISSING_GEANT_COORDS:
            lat, lon, country = MISSING_GEANT_COORDS[nid]
        else:
            lat, lon = float(data['Latitude']), float(data['Longitude'])
            country = str(data.get('Country', data.get('label', f'G{nid}')))
        ground_nodes[nid] = {
            'label': str(data.get('label', f'G{nid}')),
            'layer': 0, 'segment': 'ground',
            'lat': round(lat, 4), 'lon': round(lon, 4), 'alt_km': 0.0,
            'ecef': geodetic_to_ecef(lat, lon, 0.0),
            'cpu': int(rng.integers(80, 121)),
        }
    ground_edges = []
    for u, v in geant.edges():
        dist_km = float(np.linalg.norm(ground_nodes[u]['ecef'] - ground_nodes[v]['ecef']))
        ltc_ms = round(max(0.5, (dist_km * 1.2) / C_FIBER_KM_MS), 3)
        ground_edges.append((u, v, {'bw': int(rng.integers(80, 121)), 'ltc': ltc_ms, 'link_type': 'G2G'}))

    # 2. Air (8 HAPS @ 20 km)
    num_haps, haps_alt_km = 8, 20.0
    g_coords = np.array([[ground_nodes[i]['lat'], ground_nodes[i]['lon']] for i in sorted(ground_nodes)])
    km = KMeans(n_clusters=num_haps, random_state=seed, n_init=20).fit(g_coords)
    air_offset = len(ground_nodes)
    air_nodes = {}
    for k in range(num_haps):
        nid = air_offset + k
        lat, lon = float(km.cluster_centers_[k][0]), float(km.cluster_centers_[k][1])
        air_nodes[nid] = {
            'label': f'HAPS-{k}', 'layer': 1, 'segment': 'air',
            'lat': round(lat, 4), 'lon': round(lon, 4), 'alt_km': haps_alt_km,
            'ecef': geodetic_to_ecef(lat, lon, haps_alt_km),
            'cpu': int(rng.integers(40, 71)),
        }
    a2g_edges = []
    for g_idx, g_id in enumerate(sorted(ground_nodes)):
        primary_hap = air_offset + int(km.labels_[g_idx])
        dist_km = float(np.linalg.norm(ground_nodes[g_id]['ecef'] - air_nodes[primary_hap]['ecef']))
        a2g_edges.append((g_id, primary_hap, {'bw': int(rng.integers(45, 76)), 'ltc': round(max(0.2, dist_km / C_VACUUM_KM_MS), 3), 'link_type': 'A2G'}))

    a2a_set = set()
    for a1 in sorted(air_nodes):
        dists = sorted((float(np.linalg.norm(air_nodes[a1]['ecef'] - air_nodes[a2]['ecef'])), a2) for a2 in air_nodes if a2 != a1)
        for _, a2 in dists[:2]:
            a2a_set.add((min(a1, a2), max(a1, a2)))
    a2a_edges = []
    for a1, a2 in sorted(a2a_set):
        dist_km = float(np.linalg.norm(air_nodes[a1]['ecef'] - air_nodes[a2]['ecef']))
        a2a_edges.append((a1, a2, {'bw': int(rng.integers(50, 81)), 'ltc': round(max(0.5, dist_km / C_VACUUM_KM_MS), 3), 'link_type': 'A2A'}))

    # 3. Space (Walker constellation)
    tle_entries = generate_walker_tle(tle_path, prefix, num_planes, sats_per_plane, altitude_km, inclination_deg, raan_span_deg)
    space_offset = air_offset + num_haps
    sat_recs, sat_cpu = [], {}
    for idx, (name, l1, l2, plane, slot) in enumerate(tle_entries):
        nid = space_offset + idx
        sat_recs.append((nid, name, plane, slot, Satrec.twoline2rv(l1, l2)))
        sat_cpu[nid] = int(rng.integers(20, 51))

    isl_pairs = set()
    for p in range(num_planes):
        for s in range(sats_per_plane):
            u = space_offset + p * sats_per_plane + s
            v_intra = space_offset + p * sats_per_plane + ((s + 1) % sats_per_plane)
            isl_pairs.add((min(u, v_intra), max(u, v_intra)))
            if p + 1 < num_planes or wrap_interplane:
                v_inter = space_offset + ((p + 1) % num_planes) * sats_per_plane + s
                isl_pairs.add((min(u, v_inter), max(u, v_inter)))
    isl_bw = {pair: int(rng.integers(45, 76)) for pair in sorted(isl_pairs)}

    access_bw_rng = np.random.default_rng(seed + 202)
    s2a_bw_map, s2g_bw_map = {}, {}
    gateways = sorted(ground_nodes.keys(), key=lambda n: geant.degree(n), reverse=True)[:12]

    t_start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    snapshot_graphs, snapshot_raw = [], []
    prev_dyn = None

    for t_idx in range(num_snapshots):
        dt = t_start + timedelta(seconds=t_idx * step_seconds)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        G = nx.Graph()
        for nid, info in ground_nodes.items():
            G.add_node(nid, label=info['label'], layer=0, segment='ground', lat=info['lat'], lon=info['lon'], alt_km=0.0, cpu=info['cpu'])
        for nid, info in air_nodes.items():
            G.add_node(nid, label=info['label'], layer=1, segment='air', lat=info['lat'], lon=info['lon'], alt_km=haps_alt_km, cpu=info['cpu'])

        sat_ecef = {}
        for nid, name, plane, slot, rec in sat_recs:
            err, r_teme, _ = rec.sgp4(jd, fr)
            if err != 0:
                raise RuntimeError(f'SGP4 error {err} for {name}')
            r_ecef = teme_to_ecef(np.array(r_teme, dtype=float), jd, fr)
            sat_ecef[nid] = r_ecef
            lat, lon, alt = ecef_to_geodetic(r_ecef)
            G.add_node(nid, label=name, layer=2, segment='space', plane=plane, slot=slot, lat=round(lat, 4), lon=round(lon, 4), alt_km=round(alt, 2), cpu=sat_cpu[nid])

        for u, v, attrs in ground_edges + a2g_edges + a2a_edges:
            G.add_edge(u, v, **attrs)
        for u, v in sorted(isl_pairs):
            dist_km = float(np.linalg.norm(sat_ecef[u] - sat_ecef[v]))
            G.add_edge(u, v, bw=isl_bw[(u, v)], ltc=round(max(1.0, dist_km / C_VACUUM_KM_MS), 3), link_type='ISL')

        dyn_edges = set()
        s2a_cnt, s2g_cnt = 0, 0
        for a_id, a_info in air_nodes.items():
            vis = sorted(((elevation_angle_deg(a_info['ecef'], pos), float(np.linalg.norm(pos - a_info['ecef'])), sid)
                          for sid, pos in sat_ecef.items()), reverse=True)
            for el, dist_km, sid in [x for x in vis if x[0] >= min_elevation_deg][:2]:
                pair = (a_id, sid)
                s2a_bw_map.setdefault(pair, int(access_bw_rng.integers(35, 61)))
                G.add_edge(a_id, sid, bw=s2a_bw_map[pair], ltc=round(max(1.0, dist_km / C_VACUUM_KM_MS), 3), link_type='S2A', elev_deg=round(el, 1))
                dyn_edges.add(pair); s2a_cnt += 1

        for g_id in gateways:
            g_ecef = ground_nodes[g_id]['ecef']
            vis = sorted(((elevation_angle_deg(g_ecef, pos), float(np.linalg.norm(pos - g_ecef)), sid)
                          for sid, pos in sat_ecef.items()), reverse=True)
            for el, dist_km, sid in [x for x in vis if x[0] >= min_elevation_deg][:1]:
                pair = (g_id, sid)
                s2g_bw_map.setdefault(pair, int(access_bw_rng.integers(30, 56)))
                G.add_edge(g_id, sid, bw=s2g_bw_map[pair], ltc=round(max(1.0, dist_km / C_VACUUM_KM_MS), 3), link_type='S2G', elev_deg=round(el, 1))
                dyn_edges.add(pair); s2g_cnt += 1

        churn = len(dyn_edges.symmetric_difference(prev_dyn)) if prev_dyn is not None else 0
        prev_dyn = dyn_edges
        snapshot_graphs.append(G)
        snapshot_raw.append((t_idx, dt, s2a_cnt, s2g_cnt, churn))

    # Annotate RCT and delta_ltc
    horizon = 10
    stats = []
    for t_idx, dt, s2a_cnt, s2g_cnt, churn in snapshot_raw:
        G = snapshot_graphs[t_idx]
        G_next = snapshot_graphs[(t_idx + 1) % num_snapshots]
        for u, v, data in G.edges(data=True):
            lt = data.get('link_type', 'G2G')
            if lt in ('G2G', 'A2G', 'A2A', 'ISL'):
                rct_steps = horizon
            else:
                rct_steps = 0
                for step_ahead in range(1, horizon + 1):
                    if snapshot_graphs[(t_idx + step_ahead) % num_snapshots].has_edge(u, v):
                        rct_steps += 1
                    else:
                        break
            data['rct'] = round(rct_steps / float(horizon), 3)
            data['delta_ltc'] = round(float(G_next.edges[u, v]['ltc']) - float(data['ltc']), 3) if G_next.has_edge(u, v) else 10.0

        nx.write_gml(G, os.path.join(snap_dir, f'sagin_t{t_idx:02d}.gml'))
        if t_idx == 0:
            nx.write_gml(G, default_gml)
        ltcs = [d['ltc'] for _, _, d in G.edges(data=True)]
        stats.append({
            't_idx': t_idx, 'num_nodes': G.number_of_nodes(), 'num_edges': G.number_of_edges(),
            'connected': nx.is_connected(G), 's2a_links': s2a_cnt, 's2g_links': s2g_cnt,
            'dynamic_link_churn': churn, 'ltc_mean_ms': round(float(np.mean(ltcs)), 2),
        })

    meta = {
        'name': f'SAGIN-GEANT-HAPS-{prefix}',
        'altitude_km': altitude_km,
        'inclination_deg': inclination_deg,
        'node_counts': {'ground': len(ground_nodes), 'air': len(air_nodes), 'space': len(sat_recs), 'total': len(ground_nodes) + len(air_nodes) + len(sat_recs)},
        'snapshots': stats,
    }
    json.dump(meta, open(os.path.join(sub_dir, 'sagin_metadata.json'), 'w', encoding='utf-8'), indent=2)
    churns = [s['dynamic_link_churn'] for s in stats[1:]]
    print(f"[{key}] nodes={meta['node_counts']['total']} (space={len(sat_recs)}), "
          f"t0_edges={stats[0]['num_edges']}, all_connected={all(s['connected'] for s in stats)}, "
          f"avg_churn={np.mean(churns):.1f}/60s, ltc_mean={stats[0]['ltc_mean_ms']}ms")
    return meta


if __name__ == '__main__':
    # OneWeb-176: 1200 km polar Walker-Star (8 planes x 16 sats = 128 LEO)
    build_constellation(
        key='oneweb', prefix='ONEWEB', num_planes=8, sats_per_plane=16,
        altitude_km=1200.0, inclination_deg=87.9, raan_span_deg=180.0, wrap_interplane=False,
    )
    # Starlink-264: 550 km inclined Walker-Delta (12 planes x 18 sats = 216 LEO)
    build_constellation(
        key='starlink', prefix='STARLINK', num_planes=12, sats_per_plane=18,
        altitude_km=550.0, inclination_deg=53.0, raan_span_deg=360.0, wrap_interplane=True,
    )
