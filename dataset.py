"""
Next-POI Dataset

"""

import os
from typing import List, Dict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader


class NextPOIDataset(Dataset):
    def __init__(self, samples: List[Dict], max_seq_len: int = 20, split_name: str = "train"):
        self.samples = samples
        self.max_seq_len = max_seq_len
        print(f"[{split_name}] samples: {len(self.samples):,}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        poi_seq = s["poi_seq"][-self.max_seq_len:]
        return (
            torch.tensor(poi_seq, dtype=torch.long),
            torch.tensor(s["target"], dtype=torch.long),
            torch.tensor(s["user_idx"], dtype=torch.long),
            s["user_id"],
        )


def collate_fn(batch):
    poi_seqs, targets, user_idxs, user_ids = zip(*batch)
    lengths = [len(x) for x in poi_seqs]
    max_len = max(lengths)

    padded = torch.zeros(len(batch), max_len, dtype=torch.long)
    for i, seq in enumerate(poi_seqs):
        padded[i, : len(seq)] = seq

    return (
        padded,
        torch.tensor(lengths, dtype=torch.long),
        torch.stack(targets),
        torch.stack(user_idxs),
        list(user_ids),
    )


def _load_split(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["user_id"] = df["user_id"].astype(str)
    df["poi_idx"] = df["poi_idx"].astype(np.int64)
    return df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def _build_user_trajectories(train_df, val_df, test_df):
    train_df, val_df, test_df = train_df.copy(), val_df.copy(), test_df.copy()
    train_df["split"], val_df["split"], test_df["split"] = 0, 1, 2
    full = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return full.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def _make_samples_from_full(
    full_df,
    target_split: int,
    user2id: dict,
    max_seq_len: int = 20,
    min_prefix_len: int = 1,
    session_hours: float = 6.0,
    use_session_cut: bool = True,
):
    samples = []
    for user_id, group in full_df.groupby("user_id"):
        group = group.sort_values("timestamp")
        pois = group["poi_idx"].to_numpy(dtype=np.int64)
        times = group["timestamp"].to_numpy()
        splits = group["split"].to_numpy(dtype=np.int64)
        n = len(pois)
        if n < 2:
            continue

        if use_session_cut:
            diffs = np.diff(times).astype("timedelta64[s]").astype(np.float64) / 3600.0
            session_ids = np.zeros(n, dtype=np.int64)
            sid = 0
            for i, d in enumerate(diffs):
                if d > session_hours:
                    sid += 1
                session_ids[i + 1] = sid
        else:
            session_ids = np.zeros(n, dtype=np.int64)

        uidx = user2id[str(user_id)]
        for i in range(1, n):
            if splits[i] != target_split:
                continue
            left = 0
            if use_session_cut:
                cur_sess = session_ids[i]
                left = int(np.searchsorted(session_ids, cur_sess, side="left"))
            start = max(left, i - max_seq_len)
            prefix = pois[start:i]
            if len(prefix) < min_prefix_len:
                continue
            samples.append(
                {
                    "poi_seq": prefix.tolist(),
                    "target": int(pois[i]),
                    "user_id": str(user_id),
                    "user_idx": int(uidx),
                }
            )
    return samples


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    max_seq_len: int = 20,
    session_hours: float = 6.0,
    num_workers: int = 0,
    use_session_cut: bool = True,
):
    train_df = _load_split(os.path.join(data_dir, "train.txt"))
    val_df = _load_split(os.path.join(data_dir, "val.txt"))
    test_df = _load_split(os.path.join(data_dir, "test.txt"))
    full_df = _build_user_trajectories(train_df, val_df, test_df)

    users = sorted(full_df["user_id"].astype(str).unique())
    user2id = {u: i for i, u in enumerate(users)}
    print(f"Num users: {len(user2id)}")

    train_samples = _make_samples_from_full(
        full_df, 0, user2id, max_seq_len, session_hours=session_hours, use_session_cut=use_session_cut
    )
    val_samples = _make_samples_from_full(
        full_df, 1, user2id, max_seq_len, session_hours=session_hours, use_session_cut=use_session_cut
    )
    test_samples = _make_samples_from_full(
        full_df, 2, user2id, max_seq_len, session_hours=session_hours, use_session_cut=use_session_cut
    )

    train_set = NextPOIDataset(train_samples, max_seq_len, "train")
    val_set = NextPOIDataset(val_samples, max_seq_len, "val")
    test_set = NextPOIDataset(test_samples, max_seq_len, "test")

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader, len(user2id)