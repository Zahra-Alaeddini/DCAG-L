"""
Complete Preprocessing Pipeline for Next POI Recommendation
Supports:
  - Foursquare-NYC  (CSV)
  - Gowalla-LA-SF
  - Foursquare-WA-BA
      userid, placeid, datetime|time, lng, lat, spot_categ, ...

Output:
  - train.txt / val.txt / test.txt
  - poi2id.pkl / cat2id.pkl / id2poi.pkl / id2cat.pkl
  - statistics.txt
"""

import os
import pickle
import pandas as pd
import numpy as np
from datetime import datetime
from tqdm import tqdm
import argparse

MIN_USER_CHECKINS = 10
MIN_POI_CHECKINS = 10
SESSION_THRESHOLD_HOURS = 6
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1


def load_foursquare_csv(path, dataset_name="NYC"):

    print(f"Loading Foursquare {dataset_name} from CSV: {path} ...")

    try:
        df = pd.read_csv(path, sep=",", low_memory=False)
    except Exception:
        df = pd.read_csv(path, sep="\t", low_memory=False)

    print("Original columns:", df.columns.tolist())
    df.columns = [str(c).strip().lower().replace(" ", "") for c in df.columns]

    final_mapping = {
        "userid": "user_id",
        "venueid": "poi_id",
        "venuecategoryid": "cat_id",
        "venuecategory": "category",
        "latitude": "latitude",
        "longitude": "longitude",
        "timezoneoffset": "timezone_offset",
        "utctimestamp": "utc_time",
    }
    df = df.rename(columns={k: v for k, v in final_mapping.items() if k in df.columns})

    required_cols = ["user_id", "poi_id", "utc_time", "latitude", "longitude", "category"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after renaming: {missing}\nAvailable: {df.columns.tolist()}")

    def parse_time(x):
        x = str(x)
        try:
            return datetime.strptime(x, "%a %b %d %H:%M:%S +0000 %Y")
        except Exception:
            try:
                return pd.to_datetime(x)
            except Exception:
                return pd.NaT

    df["timestamp"] = df["utc_time"].apply(parse_time)
    df = df[["user_id", "poi_id", "timestamp", "latitude", "longitude", "category"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["poi_id"] = df["poi_id"].astype(str)
    df["category"] = df["category"].astype(str)
    df = df.dropna(subset=["timestamp"])

    print(f"Raw records after loading: {len(df):,}")
    return df


def _parse_flexible_time(series: pd.Series) -> pd.Series:

    ts = pd.to_datetime(series, errors="coerce", utc=True)

    if ts.isna().mean() > 0.2:
        def _one(x):
            x = str(x)
            for fmt in (
                "%a %b %d %H:%M:%S %z %Y",
                "%a %b %d %H:%M:%S +0000 %Y",
                "%Y-%m-%d %H:%M:%S",
                "%Y-%m-%dT%H:%M:%SZ",
            ):
                try:
                    return datetime.strptime(x, fmt)
                except Exception:
                    continue
            try:
                return pd.to_datetime(x)
            except Exception:
                return pd.NaT

        ts = series.apply(_one)
        ts = pd.to_datetime(ts, errors="coerce", utc=True)

    try:
        ts = ts.dt.tz_localize(None)
    except Exception:
        pass
    return ts


def load_gowalla_csv(path):

    print(f"Loading Gowalla style CSV from {path} ...")

    try:
        df = pd.read_csv(path, sep=",", low_memory=False)
    except Exception:
        df = pd.read_csv(path, sep="\t", low_memory=False)

    print("Original columns:", df.columns.tolist())

    df.columns = [
        str(c).strip().lower().replace(" ", "").replace("-", "")
        for c in df.columns
    ]

    rename = {
        # user
        "userid": "user_id",
        "user": "user_id",
        "uid": "user_id",
        # poi
        "placeid": "poi_id",
        "poiid": "poi_id",
        "locationid": "poi_id",
        "venueid": "poi_id",
        "vid": "poi_id",
        # time
        "datetime": "timestamp",
        "timestamp": "timestamp",
        "time": "timestamp",
        "utc": "timestamp",
        "utctime": "timestamp",
        "utctimestamp": "timestamp",
        "checkintime": "timestamp",
        # coords
        "lng": "longitude",
        "lon": "longitude",
        "long": "longitude",
        "longitude": "longitude",
        "lat": "latitude",
        "latitude": "latitude",
        # category
        "spot_categ": "category",
        "spotcateg": "category",
        "category": "category",
        "venuecategory": "category",
        "cat": "category",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    required = ["user_id", "poi_id", "timestamp", "latitude", "longitude"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}\nAvailable: {df.columns.tolist()}")

    if "category" not in df.columns:
        df["category"] = "unknown"
    else:
        df["category"] = df["category"].astype(str).fillna("unknown")

    df["timestamp"] = _parse_flexible_time(df["timestamp"])

    df = df[["user_id", "poi_id", "timestamp", "latitude", "longitude", "category"]].copy()
    df["user_id"] = df["user_id"].astype(str)
    df["poi_id"] = df["poi_id"].astype(str)
    df["latitude"] = pd.to_numeric(df["latitude"], errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")

    before = len(df)
    df = df.dropna(subset=["timestamp", "latitude", "longitude"]).copy()
    df["latitude"] = df["latitude"].astype(np.float32)
    df["longitude"] = df["longitude"].astype(np.float32)

    print(f"Dropped {before - len(df):,} rows with bad time/coords")
    print(f"Raw records: {len(df):,}")
    print(f"Users: {df['user_id'].nunique():,} | POIs: {df['poi_id'].nunique():,}")
    return df


def filter_users_pois_memory_efficient(df, min_user=MIN_USER_CHECKINS, min_poi=MIN_POI_CHECKINS):
    print("Filtering inactive users and unpopular POIs (memory efficient) ...")

    user_counts = df["user_id"].value_counts()
    poi_counts = df["poi_id"].value_counts()
    valid_users = set(user_counts[user_counts >= min_user].index)
    valid_pois = set(poi_counts[poi_counts >= min_poi].index)
    df = df[df["user_id"].isin(valid_users) & df["poi_id"].isin(valid_pois)].copy()

    user_counts = df["user_id"].value_counts()
    poi_counts = df["poi_id"].value_counts()
    valid_users = set(user_counts[user_counts >= min_user].index)
    valid_pois = set(poi_counts[poi_counts >= min_poi].index)
    df = df[df["user_id"].isin(valid_users) & df["poi_id"].isin(valid_pois)].copy()

    print(
        f"After filtering → records: {len(df):,} | "
        f"users: {df['user_id'].nunique():,} | pois: {df['poi_id'].nunique():,}"
    )
    return df


def create_sessions(df, threshold_hours=SESSION_THRESHOLD_HOURS):
    print(f"Creating sessions with threshold = {threshold_hours} hours ...")
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

    sessions = []
    session_id = 0

    for user, group in tqdm(df.groupby("user_id"), desc="Building sessions"):
        group = group.sort_values("timestamp")
        times = group["timestamp"].values
        time_diffs = np.diff(times).astype("timedelta64[s]").astype(np.float64) / 3600.0

        session_ids = [session_id]
        for diff in time_diffs:
            if diff > threshold_hours:
                session_id += 1
            session_ids.append(session_id)

        group = group.copy()
        group["session_id"] = session_ids
        sessions.append(group)
        session_id += 1

    df_sess = pd.concat(sessions, ignore_index=True)
    sess_len = df_sess.groupby("session_id").size()
    valid_sess = sess_len[sess_len >= 2].index
    df_sess = df_sess[df_sess["session_id"].isin(valid_sess)].copy()

    print(f"Number of valid sessions: {df_sess['session_id'].nunique():,}")
    return df_sess


def build_mappings(df):
    pois = sorted(df["poi_id"].unique())
    cats = sorted(df["category"].unique())

    poi2id = {poi: idx for idx, poi in enumerate(pois)}
    id2poi = {idx: poi for poi, idx in poi2id.items()}
    cat2id = {cat: idx for idx, cat in enumerate(cats)}
    id2cat = {idx: cat for cat, idx in cat2id.items()}

    df = df.copy()
    df["poi_idx"] = df["poi_id"].map(poi2id)
    df["cat_idx"] = df["category"].map(cat2id)
    return df, poi2id, id2poi, cat2id, id2cat


def split_train_val_test(df, train_ratio=0.8, val_ratio=0.1):
    print("Splitting into Train / Val / Test (time-based per user) ...")
    train_list, val_list, test_list = [], [], []

    for user, group in tqdm(df.groupby("user_id"), desc="Splitting"):
        group = group.sort_values("timestamp")
        n = len(group)
        if n < 5:
            train_list.append(group)
            continue
        train_end = int(n * train_ratio)
        val_end = int(n * (train_ratio + val_ratio))
        train_list.append(group.iloc[:train_end])
        val_list.append(group.iloc[train_end:val_end])
        test_list.append(group.iloc[val_end:])

    train_df = pd.concat(train_list, ignore_index=True)
    val_df = pd.concat(val_list, ignore_index=True)
    test_df = pd.concat(test_list, ignore_index=True)

    print(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    return train_df, val_df, test_df


def save_outputs(train_df, val_df, test_df, poi2id, id2poi, cat2id, id2cat, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cols = ["user_id", "poi_idx", "timestamp", "latitude", "longitude", "cat_idx"]

    for name, d in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = os.path.join(out_dir, f"{name}.txt")
        d[cols].to_csv(path, sep="\t", index=False, header=True)
        print(f"Saved {path}")

    with open(os.path.join(out_dir, "poi2id.pkl"), "wb") as f:
        pickle.dump(poi2id, f)
    with open(os.path.join(out_dir, "id2poi.pkl"), "wb") as f:
        pickle.dump(id2poi, f)
    with open(os.path.join(out_dir, "cat2id.pkl"), "wb") as f:
        pickle.dump(cat2id, f)
    with open(os.path.join(out_dir, "id2cat.pkl"), "wb") as f:
        pickle.dump(id2cat, f)

    stats = {
        "num_users": int(train_df["user_id"].nunique()),
        "num_pois": len(poi2id),
        "num_categories": len(cat2id),
        "train_records": len(train_df),
        "val_records": len(val_df),
        "test_records": len(test_df),
    }
    with open(os.path.join(out_dir, "statistics.txt"), "w") as f:
        for k, v in stats.items():
            f.write(f"{k}: {v}\n")

    print("Statistics:", stats)
    print(f"All files saved to → {out_dir}")


def process_dataset(raw_path, dataset_name, out_dir, session_hours=6):
    name = dataset_name.upper()

    if name == "NYC":
        df = load_foursquare_csv(raw_path, dataset_name=name)
    elif name in ("WA-BA", "GOWALLA-LA", "LA", "TKY"):

        df = load_gowalla_csv(raw_path)
    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            "Choose one of: NYC, WA-BA, Gowalla-LA"
        )

    df = filter_users_pois_memory_efficient(df, MIN_USER_CHECKINS, MIN_POI_CHECKINS)
    df = create_sessions(df, threshold_hours=session_hours)
    df, poi2id, id2poi, cat2id, id2cat = build_mappings(df)
    train_df, val_df, test_df = split_train_val_test(df, TRAIN_RATIO, VAL_RATIO)
    save_outputs(train_df, val_df, test_df, poi2id, id2poi, cat2id, id2cat, out_dir)
    return train_df, val_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["NYC", "WA-BA", "Gowalla-LA-SF"],
        help="NYC = Foursquare CSV; WA-BA / Gowalla-LA-SF = Gowalla style CSV",
    )
    parser.add_argument("--raw_path", type=str, required=True, help="Path to raw file")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory")
    parser.add_argument("--session_hours", type=float, default=6.0)
    args = parser.parse_args()

    if args.out_dir is None:
        args.out_dir = f"./data/processed/{args.dataset}"

    process_dataset(
        raw_path=args.raw_path,
        dataset_name=args.dataset,
        out_dir=args.out_dir,
        session_hours=args.session_hours,
    )