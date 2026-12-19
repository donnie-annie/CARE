"""Generate 350 continuous SGP4 orbital snapshots (+ 10 lookahead buffer snapshots = 360 total)
for Iridium-114, OneWeb-176, and Starlink-264 with ZERO periodic wrap-around.

Each slot t in [0, 349] spans 60s (total 21,000s = 5.83 hours), easily covering 1000-VN
online arrivals (expected ~12,500s) plus tail service lifetimes (~500-2,000s).
RCT and delta_ltc at every slot t in [0, 349] are computed from genuine future SGP4
snapshots [t+1 .. t+10] with NO modulo wrap-around artifacts.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import networkx as nx
import numpy as np
from sgp4.api import Satrec, jday
from sklearn.cluster import KMeans

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from build_sagin_scenario import (
    C_FIBER_KM_MS,
    C_VACUUM_KM_MS,
    GEANT_GML,
    MISSING_GEANT_COORDS,
    OUT_DIR,
    ecef_to_geodetic,
    elevation_angle_deg,
    geodetic_to_ecef,
    teme_to_ecef,
)
from build_constellations import generate_walker_tle

CONT_ROOT = os.path.join(OUT_DIR, "continuous")


def build_continuous_constellation(
    key: str,
    prefix: str,
    num_planes: int,
    sats_per_plane: int,
    altitude_km: float,
    inclination_deg: float,
    raan_span_deg: float,
    wrap_interplane: bool,
    num_sim_snapshots: int = 350,
    horizon: int = 10,
    step_seconds: int = 60,
    min_elevation_deg: float = 15.0,
    seed: int = 0,
) -> dict:
    t0 = time.time()
    total_raw = num_sim_snapshots + horizon
    sub_dir = os.path.join(CONT_ROOT, key)
    snap_dir = os.path.join(sub_dir, "snapshots")
    os.makedirs(snap_dir, exist_ok=True)
    tle_path = os.path.join(sub_dir, f"{key}_walker.tle")
    default_gml = os.path.join(sub_dir, f"sagin_geant_{key}.gml")

    rng = np.random.default_rng(seed)

    # 1. Ground (GEANT 40 nodes)
    geant = nx.read_gml(GEANT_GML, label="id")
    ground_nodes = {}
    for nid, data in sorted(geant.nodes(data=True)):
        if nid in MISSING_GEANT_COORDS:
            lat, lon, _ = MISSING_GEANT_COORDS[nid]
        else:
            lat, lon = float(data["Latitude"]), float(data["Longitude"])
        ground_nodes[nid] = {
            "label": str(data.get("label", f"G{nid}")),
            "layer": 0,
            "segment": "ground",
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "alt_km": 0.0,
            "ecef": geodetic_to_ecef(lat, lon, 0.0),
            "cpu": int(rng.integers(80, 121)),
        }
    ground_edges = []
    for u, v in geant.edges():
        dist_km = float(np.linalg.norm(ground_nodes[u]["ecef"] - ground_nodes[v]["ecef"]))
        ltc_ms = round(max(0.5, (dist_km * 1.2) / C_FIBER_KM_MS), 3)
        ground_edges.append((u, v, {"bw": int(rng.integers(80, 121)), "ltc": ltc_ms, "link_type": "G2G"}))

    # 2. Air (8 HAPS @ 20 km)
    num_haps, haps_alt_km = 8, 20.0
    g_coords = np.array([[ground_nodes[i]["lat"], ground_nodes[i]["lon"]] for i in sorted(ground_nodes)])
    km = KMeans(n_clusters=num_haps, random_state=seed, n_init=20).fit(g_coords)
    air_offset = len(ground_nodes)
    air_nodes = {}
    for k in range(num_haps):
        nid = air_offset + k
        lat, lon = float(km.cluster_centers_[k][0]), float(km.cluster_centers_[k][1])
        air_nodes[nid] = {
            "label": f"HAPS-{k}",
            "layer": 1,
            "segment": "air",
            "lat": round(lat, 4),
            "lon": round(lon, 4),
            "alt_km": haps_alt_km,
            "ecef": geodetic_to_ecef(lat, lon, haps_alt_km),
            "cpu": int(rng.integers(40, 71)),
        }
    a2g_edges = []
    for g_idx, g_id in enumerate(sorted(ground_nodes)):
        primary_hap = air_offset + int(km.labels_[g_idx])
        dist_km = float(np.linalg.norm(ground_nodes[g_id]["ecef"] - air_nodes[primary_hap]["ecef"]))
        ltc_ms = round(max(0.2, dist_km / C_VACUUM_KM_MS), 3)
        a2g_edges.append((g_id, primary_hap, {"bw": int(rng.integers(45, 76)), "ltc": ltc_ms, "link_type": "A2G"}))
    a2a_set = set()
    for a1 in sorted(air_nodes):
        dists = sorted(
            (float(np.linalg.norm(air_nodes[a1]["ecef"] - air_nodes[a2]["ecef"])), a2)
            for a2 in air_nodes if a2 != a1
        )
        for _, a2 in dists[:2]:
            a2a_set.add((min(a1, a2), max(a1, a2)))
    a2a_edges = []
    for a1, a2 in sorted(a2a_set):
        dist_km = float(np.linalg.norm(air_nodes[a1]["ecef"] - air_nodes[a2]["ecef"]))
        ltc_ms = round(max(0.5, dist_km / C_VACUUM_KM_MS), 3)
        a2a_edges.append((a1, a2, {"bw": int(rng.integers(50, 81)), "ltc": ltc_ms, "link_type": "A2A"}))

    # 3. Space (Walker LEO via SGP4)
    tle_entries = generate_walker_tle(
        tle_path, prefix, num_planes, sats_per_plane, altitude_km, inclination_deg, raan_span_deg
    )
    space_offset = air_offset + num_haps
    sat_recs, sat_cpu = [], {}
    for idx, (name, l1, l2, plane, slot) in enumerate(tle_entries):
        nid = space_offset + idx
        sat_recs.append((nid, name, plane, slot, Satrec.twoline2rv(l1, l2)))
        sat_cpu[nid] = int(rng.integers(20, 51))

    isl_pairs = []
    for p in range(num_planes):
        for s in range(sats_per_plane):
            u = space_offset + p * sats_per_plane + s
            v_intra = space_offset + p * sats_per_plane + ((s + 1) % sats_per_plane)
            isl_pairs.append((u, v_intra))
            if p + 1 < num_planes:
                v_inter = space_offset + (p + 1) * sats_per_plane + s
                isl_pairs.append((u, v_inter))
            elif wrap_interplane:
                v_inter = space_offset + 0 * sats_per_plane + s
                isl_pairs.append((u, v_inter))
    isl_bw = {pair: int(rng.integers(40, 71)) for pair in isl_pairs}

    gateways = sorted(ground_nodes.keys(), key=lambda n: geant.degree(n), reverse=True)[:12]
    t_epoch = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    access_bw_rng = np.random.default_rng(seed + 101)
    s2a_bw_map, s2g_bw_map = {}, {}

    # 4. Propagate 360 continuous SGP4 snapshots (350 sim + 10 lookahead)
    raw_graphs = []
    churns = []
    prev_dyn = None
    for t_idx in range(total_raw):
        dt = t_epoch + timedelta(seconds=t_idx * step_seconds)
        jd, fr = jday(dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second)
        G = nx.Graph()
        for nid, nd in ground_nodes.items():
            G.add_node(nid, label=nd["label"], layer=0, segment="ground",
                       lat=nd["lat"], lon=nd["lon"], alt_km=0.0, cpu=nd["cpu"])
        for nid, nd in air_nodes.items():
            G.add_node(nid, label=nd["label"], layer=1, segment="air",
                       lat=nd["lat"], lon=nd["lon"], alt_km=nd["alt_km"], cpu=nd["cpu"])

        sat_ecef = {}
        for nid, name, plane, slot, rec in sat_recs:
            err, r_teme, _ = rec.sgp4(jd, fr)
            if err != 0:
                raise RuntimeError(f"SGP4 error {err} for {name} at t={t_idx}")
            r_ecef = teme_to_ecef(np.array(r_teme, dtype=float), jd, fr)
            sat_ecef[nid] = r_ecef
            lat, lon, alt = ecef_to_geodetic(r_ecef)
            G.add_node(nid, label=name, layer=2, segment="space",
                       plane=plane, slot=slot,
                       lat=round(lat, 4), lon=round(lon, 4), alt_km=round(alt, 2),
                       cpu=sat_cpu[nid])

        for u, v, d in ground_edges + a2g_edges + a2a_edges:
            G.add_edge(u, v, **d)
        for u, v in isl_pairs:
            dist_km = float(np.linalg.norm(sat_ecef[u] - sat_ecef[v]))
            ltc_ms = round(max(0.5, dist_km / C_VACUUM_KM_MS), 3)
            G.add_edge(u, v, bw=isl_bw[(u, v)], ltc=ltc_ms, link_type="ISL")

        dyn_edges = set()
        for a_id in sorted(air_nodes):
            a_ecef = air_nodes[a_id]["ecef"]
            vis = []
            for s_id, s_pos in sat_ecef.items():
                el = elevation_angle_deg(a_ecef, s_pos)
                if el >= min_elevation_deg:
                    vis.append((el, float(np.linalg.norm(s_pos - a_ecef)), s_id))
            vis.sort(reverse=True)
            for el, dist_km, s_id in vis[:2]:
                pair = (a_id, s_id)
                if pair not in s2a_bw_map:
                    s2a_bw_map[pair] = int(access_bw_rng.integers(35, 61))
                ltc_ms = round(max(1.0, dist_km / C_VACUUM_KM_MS), 3)
                G.add_edge(a_id, s_id, bw=s2a_bw_map[pair], ltc=ltc_ms, link_type="S2A", elev_deg=round(el, 1))
                dyn_edges.add(pair)

        for g_id in gateways:
            g_ecef = ground_nodes[g_id]["ecef"]
            vis = []
            for s_id, s_pos in sat_ecef.items():
                el = elevation_angle_deg(g_ecef, s_pos)
                if el >= min_elevation_deg:
                    vis.append((el, float(np.linalg.norm(s_pos - g_ecef)), s_id))
            vis.sort(reverse=True)
            for el, dist_km, s_id in vis[:1]:
                pair = (g_id, s_id)
                if pair not in s2g_bw_map:
                    s2g_bw_map[pair] = int(access_bw_rng.integers(30, 56))
                ltc_ms = round(max(1.0, dist_km / C_VACUUM_KM_MS), 3)
                G.add_edge(g_id, s_id, bw=s2g_bw_map[pair], ltc=ltc_ms, link_type="S2G", elev_deg=round(el, 1))
                dyn_edges.add(pair)

        if prev_dyn is not None and t_idx < num_sim_snapshots:
            churns.append(len(dyn_edges.symmetric_difference(prev_dyn)))
        prev_dyn = dyn_edges
        raw_graphs.append(G)

    # 5. Annotate genuine non-wrapping RCT & delta_ltc for t_idx in [0, num_sim_snapshots-1]
    all_connected = True
    for t_idx in range(num_sim_snapshots):
        G = raw_graphs[t_idx]
        G_next = raw_graphs[t_idx + 1]  # NO MODULO WRAP!
        if not nx.is_connected(G):
            all_connected = False
        for u, v, data in G.edges(data=True):
            lt = data.get("link_type", "G2G")
            if lt in ("G2G", "A2G", "A2A", "ISL"):
                rct_steps = horizon
            else:
                rct_steps = 0
                for step_ahead in range(1, horizon + 1):
                    if raw_graphs[t_idx + step_ahead].has_edge(u, v):  # NO MODULO WRAP!
                        rct_steps += 1
                    else:
                        break
            data["rct"] = round(rct_steps / float(horizon), 3)
            if G_next.has_edge(u, v):
                data["delta_ltc"] = round(float(G_next.edges[u, v]["ltc"]) - float(data["ltc"]), 3)
            else:
                data["delta_ltc"] = 10.0

        snap_file = os.path.join(snap_dir, f"sagin_t{t_idx:03d}.gml")
        nx.write_gml(G, snap_file)
        if t_idx == 0:
            nx.write_gml(G, default_gml)

    meta = {
        "key": key,
        "num_nodes": raw_graphs[0].number_of_nodes(),
        "num_edges_t0": raw_graphs[0].number_of_edges(),
        "num_sim_snapshots": num_sim_snapshots,
        "lookahead_horizon": horizon,
        "step_seconds": step_seconds,
        "total_duration_sec": num_sim_snapshots * step_seconds,
        "all_connected": all_connected,
        "avg_churn_per_slot": round(float(np.mean(churns)), 2),
        "max_churn_per_slot": int(max(churns)),
        "build_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(sub_dir, "continuous_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{key:8s}] OK ({meta['build_sec']}s) | nodes={meta['num_nodes']} edges_t0={meta['num_edges_t0']} "
          f"| 350 continuous snaps ({meta['total_duration_sec']}s) | connected={all_connected} "
          f"| avg_churn={meta['avg_churn_per_slot']}/60s (max={meta['max_churn_per_slot']})", flush=True)
    return meta


def main():
    os.makedirs(CONT_ROOT, exist_ok=True)
    build_continuous_constellation("iridium", "IRIDIUM", 6, 11, 780.0, 86.4, 180.0, False)
    build_continuous_constellation("oneweb", "ONEWEB", 8, 16, 1200.0, 87.9, 180.0, False)
    build_continuous_constellation("starlink", "STARLINK", 12, 18, 550.0, 53.0, 360.0, True)
    print("ALL 3 CONTINUOUS SGP4 CONSTELLATIONS BUILT SUCCESSFULLY!")


if __name__ == "__main__":
    main()
