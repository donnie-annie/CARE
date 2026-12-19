"""Build a realistic, reproducible Space-Air-Ground Integrated Network (SAGIN)
scenario for Virne using public datasets and classic aerospace tools.

Components:
  - Ground Segment (40 nodes): Real European backbone from SNDlib / Topology Zoo
    (`datasets/topology/Geant.gml`) with WGS-84 coordinates.
  - Air Segment (8 nodes): High-Altitude Platform Stations (HAPS, 20 km altitude,
    3GPP TR 38.811) placed via deterministic K-Means over the ground topology.
  - Space Segment (66 nodes): Iridium-NEXT Walker-Star LEO constellation
    (6 orbital planes x 11 satellites, 780 km altitude, 86.4 deg inclination)
    stored as standard NORAD 2-line TLEs and propagated with SGP4 (`sgp4`).

Outputs (under `datasets/sagin/`):
  - `iridium_next_walker.tle`: Standard NORAD TLE file (swappable with CelesTrak).
  - `sagin_geant_leo.gml`: Initial snapshot (t=0) ready for Virne `file_path`.
  - `snapshots/sagin_t00.gml` ... `sagin_t19.gml`: 20 time-slot snapshots (60s step).
  - `sagin_metadata.json`: Layer/link/latency statistics and link-churn metrics.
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

REPO_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GEANT_GML = os.path.join(REPO_DIR, 'datasets', 'topology', 'Geant.gml')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SNAP_DIR = os.path.join(OUT_DIR, 'snapshots')
TLE_PATH = os.path.join(OUT_DIR, 'iridium_next_walker.tle')

# Physical constants
R_EARTH_KM = 6378.137
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
C_VACUUM_KM_MS = 299.792458          # Speed of light in vacuum (km/ms)
C_FIBER_KM_MS = 299.792458 * 0.67    # Speed of light in optical fiber (~200.86 km/ms)
MU_EARTH = 398600.4418               # Earth gravitational parameter (km^3/s^2)

# Missing coordinates in Geant.gml (capital cities for UA, MD, BY)
MISSING_GEANT_COORDS = {
    10: (50.4501, 30.5234, 'Ukraine'),   # UA - Kyiv
    11: (47.0105, 28.8638, 'Moldova'),   # MD - Chisinau
    19: (53.9006, 27.5590, 'Belarus'),   # BY - Minsk
}


def tle_checksum(line: str) -> int:
    """Compute standard NORAD TLE modulo-10 checksum."""
    s = 0
    for ch in line[:68]:
        if ch.isdigit():
            s += int(ch)
        elif ch == '-':
            s += 1
    return s % 10


def generate_iridium_walker_tle(
    tle_path: str,
    num_planes: int = 6,
    sats_per_plane: int = 11,
    altitude_km: float = 780.0,
    inclination_deg: float = 86.4,
    epoch_year: int = 26,
    epoch_day: float = 1.0,
) -> list[tuple[str, str, str, int, int]]:
    """Generate a standard NORAD 2-line TLE file for a Walker-Star LEO constellation."""
    a_km = R_EARTH_KM + altitude_km
    period_s = 2.0 * math.pi * math.sqrt((a_km ** 3) / MU_EARTH)
    mean_motion_rev_day = 86400.0 / period_s

    entries = []
    lines_out = []
    sat_num = 50001
    for p in range(num_planes):
        # Walker-Star: planes span 180 deg in RAAN (co-rotating hemisphere)
        raan_deg = (p * 180.0 / num_planes) % 360.0
        phase_offset_deg = (p % 2) * (180.0 / sats_per_plane)
        for s in range(sats_per_plane):
            ma_deg = (s * 360.0 / sats_per_plane + phase_offset_deg) % 360.0
            name = f'IRIDIUM-P{p}S{s:02d}'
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


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_km: float) -> np.ndarray:
    """Convert WGS-84 geodetic (lat, lon, alt_km) to ECEF (km)."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    n = R_EARTH_KM / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    x = (n + alt_km) * cos_lat * math.cos(lon)
    y = (n + alt_km) * cos_lat * math.sin(lon)
    z = (n * (1.0 - WGS84_E2) + alt_km) * sin_lat
    return np.array([x, y, z], dtype=float)


def gmst_rad(jd: float, fr: float) -> float:
    """Greenwich Mean Sidereal Time (radians) for TEME -> ECEF rotation."""
    tut1 = ((jd - 2451545.0) + fr) / 36525.0
    theta_sec = (
        67310.54841
        + (876600.0 * 3600.0 + 8640184.812866) * tut1
        + 0.093104 * (tut1 ** 2)
        - 6.2e-6 * (tut1 ** 3)
    )
    return math.radians((theta_sec / 240.0) % 360.0)


def teme_to_ecef(r_teme: np.ndarray, jd: float, fr: float) -> np.ndarray:
    """Rotate TEME position vector (km) into ECEF (km)."""
    theta = gmst_rad(jd, fr)
    c, s = math.cos(theta), math.sin(theta)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    return rot @ r_teme


def ecef_to_geodetic(r: np.ndarray) -> tuple[float, float, float]:
    """Approximate ECEF (km) -> (lat_deg, lon_deg, alt_km)."""
    x, y, z = float(r[0]), float(r[1]), float(r[2])
    lon = math.degrees(math.atan2(y, x))
    p = math.hypot(x, y)
    lat = math.degrees(math.atan2(z, p))
    alt = math.sqrt(x * x + y * y + z * z) - R_EARTH_KM
    return lat, lon, alt


def elevation_angle_deg(observer_ecef: np.ndarray, target_ecef: np.ndarray) -> float:
    """Compute elevation angle (degrees) of target as seen from observer."""
    vec = target_ecef - observer_ecef
    dist = np.linalg.norm(vec)
    if dist < 1e-6:
        return 90.0
    up = observer_ecef / np.linalg.norm(observer_ecef)
    sin_el = float(np.clip(np.dot(vec, up) / dist, -1.0, 1.0))
    return math.degrees(math.asin(sin_el))


def build_scenario(
    num_haps: int = 8,
    haps_alt_km: float = 20.0,
    num_snapshots: int = 20,
    step_seconds: int = 60,
    min_elevation_deg: float = 15.0,
    seed: int = 0,
) -> dict:
    os.makedirs(SNAP_DIR, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Ground Segment (GEANT 40 nodes, 61 fiber links)
    geant = nx.read_gml(GEANT_GML, label='id')
    ground_nodes = {}
    for nid, data in sorted(geant.nodes(data=True)):
        if nid in MISSING_GEANT_COORDS:
            lat, lon, country = MISSING_GEANT_COORDS[nid]
        else:
            lat = float(data['Latitude'])
            lon = float(data['Longitude'])
            country = str(data.get('Country', data.get('label', f'G{nid}')))
        ecef = geodetic_to_ecef(lat, lon, 0.0)
        ground_nodes[nid] = {
            'label': str(data.get('label', f'G{nid}')),
            'country': country,
            'layer': 0,
            'segment': 'ground',
            'lat': round(lat, 4),
            'lon': round(lon, 4),
            'alt_km': 0.0,
            'ecef': ecef,
            'cpu': int(rng.integers(80, 121)),
        }

    ground_edges = []
    for u, v in geant.edges():
        dist_km = float(np.linalg.norm(ground_nodes[u]['ecef'] - ground_nodes[v]['ecef']))
        # Terrestrial fiber route factor ~1.2x chord distance
        ltc_ms = round(max(0.5, (dist_km * 1.2) / C_FIBER_KM_MS), 3)
        bw = int(rng.integers(80, 121))
        ground_edges.append((u, v, {'bw': bw, 'ltc': ltc_ms, 'link_type': 'G2G'}))

    # 2. Air Segment (8 HAPS at 20 km altitude via K-Means over GEANT coords)
    g_coords = np.array([[ground_nodes[i]['lat'], ground_nodes[i]['lon']] for i in sorted(ground_nodes)])
    km = KMeans(n_clusters=num_haps, random_state=seed, n_init=20).fit(g_coords)
    air_offset = len(ground_nodes)  # 40
    air_nodes = {}
    for k in range(num_haps):
        nid = air_offset + k
        lat, lon = float(km.cluster_centers_[k][0]), float(km.cluster_centers_[k][1])
        ecef = geodetic_to_ecef(lat, lon, haps_alt_km)
        air_nodes[nid] = {
            'label': f'HAPS-{k}',
            'country': 'Air',
            'layer': 1,
            'segment': 'air',
            'lat': round(lat, 4),
            'lon': round(lon, 4),
            'alt_km': haps_alt_km,
            'ecef': ecef,
            'cpu': int(rng.integers(40, 71)),
        }

    # Static A2G (each ground node connects to its assigned cluster HAP + nearest backup within 700 km)
    a2g_edges = []
    for g_idx, g_id in enumerate(sorted(ground_nodes)):
        primary_hap = air_offset + int(km.labels_[g_idx])
        dist_km = float(np.linalg.norm(ground_nodes[g_id]['ecef'] - air_nodes[primary_hap]['ecef']))
        ltc_ms = round(max(0.2, dist_km / C_VACUUM_KM_MS), 3)
        a2g_edges.append((g_id, primary_hap, {'bw': int(rng.integers(45, 76)), 'ltc': ltc_ms, 'link_type': 'A2G'}))

    # Static A2A mesh between nearby HAPS (within 1300 km, or 2-nearest to keep air layer connected)
    a2a_set = set()
    for a1 in sorted(air_nodes):
        dists = sorted(
            (float(np.linalg.norm(air_nodes[a1]['ecef'] - air_nodes[a2]['ecef'])), a2)
            for a2 in air_nodes
            if a2 != a1
        )
        for dist_km, a2 in dists[:2]:
            pair = (min(a1, a2), max(a1, a2))
            if pair not in a2a_set:
                a2a_set.add(pair)
    a2a_edges = []
    for a1, a2 in sorted(a2a_set):
        dist_km = float(np.linalg.norm(air_nodes[a1]['ecef'] - air_nodes[a2]['ecef']))
        ltc_ms = round(max(0.5, dist_km / C_VACUUM_KM_MS), 3)
        a2a_edges.append((a1, a2, {'bw': int(rng.integers(50, 81)), 'ltc': ltc_ms, 'link_type': 'A2A'}))

    # 3. Space Segment (66 LEO satellites, Iridium-NEXT Walker-Star, SGP4)
    tle_entries = generate_iridium_walker_tle(TLE_PATH, num_planes=6, sats_per_plane=11)
    space_offset = air_offset + num_haps  # 48
    sat_recs = []
    sat_cpu = {}
    for idx, (name, l1, l2, plane, slot) in enumerate(tle_entries):
        nid = space_offset + idx
        sat_recs.append((nid, name, plane, slot, Satrec.twoline2rv(l1, l2)))
        sat_cpu[nid] = int(rng.integers(20, 51))

    # Fixed +Grid ISL pairs (2 intra-plane + 2 inter-plane, excluding seam between plane 0 and 5)
    num_planes, sats_per_plane = 6, 11
    isl_pairs = set()
    for p in range(num_planes):
        for s in range(sats_per_plane):
            u = space_offset + p * sats_per_plane + s
            # Intra-plane neighbor
            v_intra = space_offset + p * sats_per_plane + ((s + 1) % sats_per_plane)
            isl_pairs.add((min(u, v_intra), max(u, v_intra)))
            # Inter-plane neighbor (non-seam)
            if p + 1 < num_planes:
                v_inter = space_offset + (p + 1) * sats_per_plane + s
                isl_pairs.add((min(u, v_inter), max(u, v_inter)))
    isl_bw = {pair: int(rng.integers(45, 76)) for pair in sorted(isl_pairs)}

    # Pre-assign deterministic RF/FSO access link BW per (endpoint, sat) pair
    access_bw_rng = np.random.default_rng(seed + 101)
    s2a_bw_map = {}
    s2g_bw_map = {}

    # 4. Propagate across 20 time slots (60s intervals)
    t_start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    snapshot_graphs: list[nx.Graph] = []
    snapshot_meta_raw = []
    prev_dynamic_edges = None

    for t_idx in range(num_snapshots):
        dt = t_start + timedelta(seconds=t_idx * step_seconds)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)

        G = nx.Graph()
        # Add Ground & Air nodes
        for nid, info in ground_nodes.items():
            G.add_node(
                nid, label=info['label'], layer=0, segment='ground',
                lat=info['lat'], lon=info['lon'], alt_km=0.0, cpu=info['cpu'],
            )
        for nid, info in air_nodes.items():
            G.add_node(
                nid, label=info['label'], layer=1, segment='air',
                lat=info['lat'], lon=info['lon'], alt_km=haps_alt_km, cpu=info['cpu'],
            )

        # Propagate LEO satellites via SGP4
        sat_ecef = {}
        for nid, name, plane, slot, rec in sat_recs:
            err, r_teme, _ = rec.sgp4(jd, fr)
            if err != 0:
                raise RuntimeError(f'SGP4 error {err} for {name} at t={t_idx}')
            r_ecef = teme_to_ecef(np.array(r_teme, dtype=float), jd, fr)
            sat_ecef[nid] = r_ecef
            lat, lon, alt = ecef_to_geodetic(r_ecef)
            G.add_node(
                nid, label=name, layer=2, segment='space',
                plane=plane, slot=slot,
                lat=round(lat, 4), lon=round(lon, 4), alt_km=round(alt, 2),
                cpu=sat_cpu[nid],
            )

        # Add static G2G, A2G, A2A edges
        for u, v, attrs in ground_edges + a2g_edges + a2a_edges:
            G.add_edge(u, v, **attrs)

        # Add ISL edges with real-time 3D distance delay
        for u, v in sorted(isl_pairs):
            dist_km = float(np.linalg.norm(sat_ecef[u] - sat_ecef[v]))
            ltc_ms = round(max(1.0, dist_km / C_VACUUM_KM_MS), 3)
            G.add_edge(u, v, bw=isl_bw[(u, v)], ltc=ltc_ms, link_type='ISL')

        # Dynamic S2A links: each HAP connects to top-2 highest-elevation visible LEO sats
        dyn_edges = set()
        s2a_count = 0
        for a_id, a_info in air_nodes.items():
            visible = []
            for s_id, s_pos in sat_ecef.items():
                el = elevation_angle_deg(a_info['ecef'], s_pos)
                if el >= min_elevation_deg:
                    dist_km = float(np.linalg.norm(s_pos - a_info['ecef']))
                    visible.append((el, dist_km, s_id))
            visible.sort(reverse=True)
            for el, dist_km, s_id in visible[:2]:
                pair = (a_id, s_id)
                if pair not in s2a_bw_map:
                    s2a_bw_map[pair] = int(access_bw_rng.integers(35, 61))
                ltc_ms = round(max(1.0, dist_km / C_VACUUM_KM_MS), 3)
                G.add_edge(a_id, s_id, bw=s2a_bw_map[pair], ltc=ltc_ms, link_type='S2A', elev_deg=round(el, 1))
                dyn_edges.add(pair)
                s2a_count += 1

        # Dynamic S2G links: select 12 major European gateways (highest degree in GEANT)
        # connecting to highest-elevation visible LEO sat
        gateways = sorted(ground_nodes.keys(), key=lambda n: geant.degree(n), reverse=True)[:12]
        s2g_count = 0
        for g_id in gateways:
            g_ecef = ground_nodes[g_id]['ecef']
            visible = []
            for s_id, s_pos in sat_ecef.items():
                el = elevation_angle_deg(g_ecef, s_pos)
                if el >= min_elevation_deg:
                    dist_km = float(np.linalg.norm(s_pos - g_ecef))
                    visible.append((el, dist_km, s_id))
            visible.sort(reverse=True)
            for el, dist_km, s_id in visible[:1]:
                pair = (g_id, s_id)
                if pair not in s2g_bw_map:
                    s2g_bw_map[pair] = int(access_bw_rng.integers(30, 56))
                ltc_ms = round(max(1.0, dist_km / C_VACUUM_KM_MS), 3)
                G.add_edge(g_id, s_id, bw=s2g_bw_map[pair], ltc=ltc_ms, link_type='S2G', elev_deg=round(el, 1))
                dyn_edges.add(pair)
                s2g_count += 1

        churn = 0
        if prev_dynamic_edges is not None:
            churn = len(dyn_edges.symmetric_difference(prev_dynamic_edges))
        prev_dynamic_edges = dyn_edges

        snapshot_graphs.append(G)
        snapshot_meta_raw.append((t_idx, dt, s2a_count, s2g_count, churn))

    # 5. Annotate each edge with deterministic ephemeris features:
    #    - rct: Remaining Contact Time normalized in [0, 1] over lookahead horizon H=10 slots
    #    - delta_ltc: Propagation latency rate of change (ms/slot) toward next snapshot
    horizon = 10
    snapshot_stats = []
    for t_idx, dt, s2a_count, s2g_count, churn in snapshot_meta_raw:
        G = snapshot_graphs[t_idx]
        G_next = snapshot_graphs[(t_idx + 1) % num_snapshots]
        for u, v, data in G.edges(data=True):
            lt = data.get('link_type', 'G2G')
            if lt in ('G2G', 'A2G', 'A2A', 'ISL'):
                rct_steps = horizon
            else:
                rct_steps = 0
                for step_ahead in range(1, horizon + 1):
                    G_fut = snapshot_graphs[(t_idx + step_ahead) % num_snapshots]
                    if G_fut.has_edge(u, v):
                        rct_steps += 1
                    else:
                        break
            data['rct'] = round(rct_steps / float(horizon), 3)
            if G_next.has_edge(u, v):
                data['delta_ltc'] = round(float(G_next.edges[u, v]['ltc']) - float(data['ltc']), 3)
            else:
                data['delta_ltc'] = 10.0  # Imminent link break signal

        snap_file = os.path.join(SNAP_DIR, f'sagin_t{t_idx:02d}.gml')
        nx.write_gml(G, snap_file)
        if t_idx == 0:
            nx.write_gml(G, os.path.join(OUT_DIR, 'sagin_geant_leo.gml'))

        ltcs = [d['ltc'] for _, _, d in G.edges(data=True)]
        dyn_rcts = [d['rct'] for _, _, d in G.edges(data=True) if d.get('link_type') in ('S2A', 'S2G')]
        snapshot_stats.append({
            't_idx': t_idx,
            'time_utc': dt.isoformat(),
            'num_nodes': G.number_of_nodes(),
            'num_edges': G.number_of_edges(),
            'connected': nx.is_connected(G),
            's2a_links': s2a_count,
            's2g_links': s2g_count,
            'dynamic_link_churn': churn,
            'dyn_rct_mean': round(float(np.mean(dyn_rcts)), 3) if dyn_rcts else 1.0,
            'ltc_min_ms': round(min(ltcs), 2),
            'ltc_mean_ms': round(float(np.mean(ltcs)), 2),
            'ltc_max_ms': round(max(ltcs), 2),
        })

    meta = {
        'name': 'SAGIN-GEANT-HAPS-IridiumLEO',
        'sources': {
            'ground': 'SNDlib / Topology Zoo Geant.gml (40 European backbone nodes, 61 fiber links)',
            'air': '8 HAPS nodes at 20 km altitude (3GPP TR 38.811) placed via K-Means over GEANT',
            'space': '66 LEO satellites (Iridium-NEXT Walker-Star 6x11, 780 km, 86.4 deg) propagated via SGP4',
        },
        'node_counts': {'ground': len(ground_nodes), 'air': len(air_nodes), 'space': len(sat_recs), 'total': 114},
        'static_link_counts': {'G2G': len(ground_edges), 'A2G': len(a2g_edges), 'A2A': len(a2a_edges), 'ISL': len(isl_pairs)},
        'step_seconds': step_seconds,
        'min_elevation_deg': min_elevation_deg,
        'tle_file': 'datasets/sagin/iridium_next_walker.tle',
        'default_gml': 'datasets/sagin/sagin_geant_leo.gml',
        'snapshots': snapshot_stats,
    }
    with open(os.path.join(OUT_DIR, 'sagin_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    return meta


if __name__ == '__main__':
    meta = build_scenario()
    print('=== SAGIN Scenario Built ===')
    print('Nodes:', meta['node_counts'])
    print('Static links:', meta['static_link_counts'])
    s0 = meta['snapshots'][0]
    churns = [s['dynamic_link_churn'] for s in meta['snapshots'][1:]]
    print(f"Snapshot t=0: {s0['num_nodes']} nodes, {s0['num_edges']} edges, connected={s0['connected']}, "
          f"S2A={s0['s2a_links']}, S2G={s0['s2g_links']}, "
          f"ltc=[{s0['ltc_min_ms']}, {s0['ltc_mean_ms']}, {s0['ltc_max_ms']}] ms")
    print(f"All 20 snapshots connected: {all(s['connected'] for s in meta['snapshots'])}")
    print(f"Dynamic link churn per 60s step: min={min(churns)}, avg={np.mean(churns):.1f}, max={max(churns)}")
