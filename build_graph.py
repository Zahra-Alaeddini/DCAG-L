"""
Build sparse POI-POI Transition Graph
=====================================================
Input  : train.txt
         columns = user_id, poi_idx, timestamp, latitude, longitude, cat_idx

Output :
  edge_index.npy   (2, E)     int64
  edge_attr.npy    (E, 3)     float32   [spatial, temporal, categorical]
  edge_count.npy   (E,)       int32     number of observed transitions per edge
  poi_coords.npy   (N, 2)     float32   [lat, lon]
  poi_cats.npy     (N,)       int32
  graph_stats.txt
"""

import os
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm


SESSION_THRESHOLD_HOURS = 6.0
MIN_EDGE_COUNT = 1


def haversine_km(lat1, lon1, lat2, lon2):

    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return (2.0 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))).astype(np.float32)


def normalize(x, mode="minmax", eps=1e-8):

    x = np.asarray(x, dtype=np.float32)
    if mode == "log":
        x = np.log1p(np.maximum(x, 0.0))
    xmin, xmax = float(np.min(x)), float(np.max(x))
    if xmax - xmin < eps:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - xmin) / (xmax - xmin + eps)).astype(np.float32)


def load_train(train_path):
    print(f"Loading train data from: {train_path}")
    df = pd.read_csv(train_path, sep="\t")
    required = ["user_id", "poi_idx", "timestamp", "latitude", "longitude", "cat_idx"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in train.txt: {missing}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["user_id"] = df["user_id"].astype(str)
    df["poi_idx"] = df["poi_idx"].astype(np.int64)
    df["cat_idx"] = df["cat_idx"].astype(np.int32)
    df["latitude"] = df["latitude"].astype(np.float32)
    df["longitude"] = df["longitude"].astype(np.float32)

    print(f"Train records : {len(df):,}")
    print(f"Users         : {df['user_id'].nunique():,}")
    print(f"POIs          : {df['poi_idx'].nunique():,}")
    return df


def build_poi_meta(df):

    num_pois = int(df["poi_idx"].max()) + 1
    print(f"Number of POI nodes: {num_pois}")

    poi_coords = np.zeros((num_pois, 2), dtype=np.float32)
    poi_cats = np.zeros((num_pois,), dtype=np.int32)

    grouped = df.groupby("poi_idx").agg(
        lat=("latitude", "mean"),
        lon=("longitude", "mean"),
        cat=("cat_idx", "first"),
    )

    idxs = grouped.index.values.astype(np.int64)
    poi_coords[idxs, 0] = grouped["lat"].values.astype(np.float32)
    poi_coords[idxs, 1] = grouped["lon"].values.astype(np.float32)
    poi_cats[idxs] = grouped["cat"].values.astype(np.int32)

    return poi_coords, poi_cats, num_pois


def build_transition_graph(df, poi_coords, poi_cats, session_hours=SESSION_THRESHOLD_HOURS):
    """
    Build sparse directed transition graph.
    - Only consecutive check-ins inside the same session are used.
    - Multiple observations of the same (src → dst) are averaged.
    - Self-loops are removed.
    """
    print(f"Building sparse transition graph (session gap = {session_hours}h) ...")

    edge_stats = defaultdict(lambda: [0.0, 0.0, 0])

    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    for _, group in tqdm(df.groupby("user_id"), desc="Collecting transitions"):
        group = group.sort_values("timestamp")
        if len(group) < 2:
            continue

        poi_seq = group["poi_idx"].to_numpy(dtype=np.int64)
        ts_seq = group["timestamp"].to_numpy()

        time_diffs = np.diff(ts_seq).astype("timedelta64[s]").astype(np.float64) / 3600.0
        breaks = np.where(time_diffs > session_hours)[0] + 1
        starts = np.concatenate([[0], breaks])
        ends = np.concatenate([breaks, [len(poi_seq)]])

        for s, e in zip(starts, ends):
            if e - s < 2:
                continue

            src = poi_seq[s : e - 1]
            dst = poi_seq[s + 1 : e]
            ts_src = ts_seq[s : e - 1]
            ts_dst = ts_seq[s + 1 : e]

            mask = src != dst
            src, dst = src[mask], dst[mask]
            ts_src, ts_dst = ts_src[mask], ts_dst[mask]
            if len(src) == 0:
                continue

            dist = haversine_km(
                poi_coords[src, 0], poi_coords[src, 1],
                poi_coords[dst, 0], poi_coords[dst, 1]
            )
            dt = (ts_dst - ts_src).astype("timedelta64[s]").astype(np.float32) / 3600.0
            dt = np.maximum(dt, 0.0)

            for i in range(len(src)):
                key = (int(src[i]), int(dst[i]))
                edge_stats[key][0] += float(dist[i])
                edge_stats[key][1] += float(dt[i])
                edge_stats[key][2] += 1

    if len(edge_stats) == 0:
        raise RuntimeError("No transitions found. Check train data or session threshold.")

    src_list, dst_list, dist_list, dt_list, cnt_list = [], [], [], [], []
    for (s, d), (sum_dist, sum_dt, cnt) in edge_stats.items():
        if cnt < MIN_EDGE_COUNT:
            continue
        src_list.append(s)
        dst_list.append(d)
        dist_list.append(sum_dist / cnt)
        dt_list.append(sum_dt / cnt)
        cnt_list.append(cnt)

    src_arr = np.asarray(src_list, dtype=np.int64)
    dst_arr = np.asarray(dst_list, dtype=np.int64)
    dist_arr = np.asarray(dist_list, dtype=np.float32)
    dt_arr = np.asarray(dt_list, dtype=np.float32)
    cnt_arr = np.asarray(cnt_list, dtype=np.int32)

    spatial = normalize(dist_arr, mode="minmax")
    temporal = normalize(dt_arr, mode="minmax")
    categorical = (poi_cats[src_arr] == poi_cats[dst_arr]).astype(np.float32)

    edge_index = np.vstack([src_arr, dst_arr]).astype(np.int64)
    edge_attr = np.stack([spatial, temporal, categorical], axis=1).astype(np.float32)

    return edge_index, edge_attr, cnt_arr


def save_graph(edge_index, edge_attr, edge_count, poi_coords, poi_cats, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    np.save(os.path.join(out_dir, "edge_index.npy"), edge_index)
    np.save(os.path.join(out_dir, "edge_attr.npy"), edge_attr)
    np.save(os.path.join(out_dir, "edge_count.npy"), edge_count)
    np.save(os.path.join(out_dir, "poi_coords.npy"), poi_coords)
    np.save(os.path.join(out_dir, "poi_cats.npy"), poi_cats)

    num_nodes = poi_coords.shape[0]
    num_edges = edge_index.shape[1]

    stats = {
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "avg_out_degree": round(num_edges / max(num_nodes, 1), 4),
        "total_transitions": int(edge_count.sum()),
        "max_edge_count": int(edge_count.max()),
        "spatial_mean": round(float(edge_attr[:, 0].mean()), 6),
        "temporal_mean": round(float(edge_attr[:, 1].mean()), 6),
        "categorical_mean": round(float(edge_attr[:, 2].mean()), 6),
        "edge_index_shape": list(edge_index.shape),
        "edge_attr_shape": list(edge_attr.shape),
    }

    with open(os.path.join(out_dir, "graph_stats.txt"), "w") as f:
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

    print("\n========== Graph Statistics ==========")
    for k, v in stats.items():
        print(f"{k:20s}: {v}")
    print(f"\nAll files saved to → {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build POI-POI Transition Graph")
    parser.add_argument("--train_path", type=str, required=True,
                        help="Path to preprocessed train.txt")
    parser.add_argument("--out_dir", type=str, required=True,
                        help="Output directory for graph files")
    parser.add_argument("--session_hours", type=float, default=6.0,
                        help="Session threshold in hours")
    args = parser.parse_args()

    df = load_train(args.train_path)

    poi_coords, poi_cats, _ = build_poi_meta(df)

    edge_index, edge_attr, edge_count = build_transition_graph(df, poi_coords, poi_cats, session_hours=args.session_hours)

    save_graph(edge_index, edge_attr, edge_count, poi_coords, poi_cats, args.out_dir)


if __name__ == "__main__":
    main()