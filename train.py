"""
Train & Evaluate DCAG-L
--------------------------------------
Total loss:
    L = L_rec + lambda_cl * L_CL + lambda_graph * L_graph + lambda_reg * L_reg
      L_rec   = CE(s, y)
      L_CL    = l1*L_SG + l2*L_SF + l3*L_GF
      L_graph = CE(s_graph, y)
      L_reg   = L2 on user / last-POI embeddings (+ Adam weight decay)

Evaluation: exact full ranking over all POIs; HR/NDCG/, MRR.
Early stopping on Val NDCG@5, ReduceLROnPlateau, grad clipping, fixed seed.

fit / evaluate / group_analysis / add_common_args are reused by ablation.py.
"""

import os
import json
import argparse
import time
import random
import pickle
import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from dataset import get_dataloaders
from model import DCAGLocal

KS = (1, 5, 10)
METRIC_ORDER = ["HR@1", "HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_graph(graph_dir, device):
    edge_index = torch.from_numpy(np.load(os.path.join(graph_dir, "edge_index.npy"))).long().to(device)
    edge_attr = torch.from_numpy(np.load(os.path.join(graph_dir, "edge_attr.npy"))).float().to(device)
    cnt_path = os.path.join(graph_dir, "edge_count.npy")
    if os.path.isfile(cnt_path):
        edge_count = torch.from_numpy(np.load(cnt_path)).float().to(device)
    else:
        print("WARNING: edge_count.npy not found -> re-run build_graph.py. Using count=1 for all edges "
              "(leave-one-out will then delete each training sample's own edge entirely).")
        edge_count = torch.ones(edge_index.size(1), device=device)
    return edge_index, edge_attr, edge_count


def load_num_pois(data_dir, edge_index):
    pkl_path = os.path.join(data_dir, "poi2id.pkl")
    if os.path.isfile(pkl_path):
        with open(pkl_path, "rb") as f:
            poi2id = pickle.load(f)
        print(f"num_pois from poi2id.pkl: {len(poi2id)}")
        return len(poi2id)

    import pandas as pd
    m = int(edge_index.max().item()) + 1
    for split in ["train", "val", "test"]:
        df = pd.read_csv(os.path.join(data_dir, f"{split}.txt"), sep="\t", usecols=["poi_idx"])
        m = max(m, int(df["poi_idx"].max()) + 1)
    print(f"num_pois inferred from files: {m}")
    return m


def load_poi_cats(data_dir, num_pois):

    import pandas as pd
    parts = [pd.read_csv(os.path.join(data_dir, f"{sp}.txt"), sep="\t", usecols=["poi_idx", "cat_idx"])
             for sp in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    first = df.drop_duplicates("poi_idx", keep="first").set_index("poi_idx")["cat_idx"]
    n_conflict = int((df.groupby("poi_idx")["cat_idx"].nunique() > 1).sum())
    num_cats = int(df["cat_idx"].max()) + 1
    cats = torch.full((num_pois,), -1, dtype=torch.long)
    idx = torch.from_numpy(first.index.values.astype(np.int64))
    cats[idx] = torch.from_numpy(first.values.astype(np.int64))
    n_missing = int((cats < 0).sum())
    if n_missing > 0:
        cats[cats < 0] = num_cats
        num_cats += 1
    print(f"POI categories: {num_cats} categories | POIs with conflicting category: {n_conflict} "
          f"| POIs without record: {n_missing}")
    return cats, num_cats


def make_model(args, num_pois, num_users, data_dir, device, **overrides):

    kw = model_kwargs(args)
    use_cat = overrides.pop("use_cat", not getattr(args, "no_cat", False))
    kw.update(overrides)
    if use_cat:
        cats, num_cats = load_poi_cats(data_dir, num_pois)
        model = DCAGLocal(num_pois=num_pois, num_users=num_users, num_cats=num_cats, use_cat=True, **kw)
        model.set_poi_categories(cats)
    else:
        model = DCAGLocal(num_pois=num_pois, num_users=num_users, use_cat=False, **kw)
    return model.to(device)


def parse_args_with_config(parser):

    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=str, default=None)
    known_cfg, _ = pre.parse_known_args()
    if known_cfg.config:
        with open(known_cfg.config) as f:
            cfg = json.load(f)
        valid = {a.dest for a in parser._actions}
        parser.set_defaults(**{k: v for k, v in cfg.items() if k in valid})
        print(f"Loaded hyper-parameters from {known_cfg.config}: "
              f"{ {k: v for k, v in cfg.items() if k in valid} }")
    return parser.parse_args()


def add_common_args(p):
    p.add_argument("--config", type=str, default=None,
                   help="JSON with hyper-parameters (e.g. best_params.json from sensitivity.py)")
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--graph_dir", type=str, required=True)
    p.add_argument("--emb_dim", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--max_seq_len", type=int, default=20)
    p.add_argument("--max_neighbors", type=int, default=128)
    p.add_argument("--graph_hidden", type=int, default=32)
    p.add_argument("--lambda_cl", type=float, default=0.05)
    p.add_argument("--lambda_graph", type=float, default=0.5)
    p.add_argument("--lambda_reg", type=float, default=0.0001)
    p.add_argument("--cl_lambdas", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   metavar=("L_SG", "L_SF", "L_GF"))
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--aug_prob", type=float, default=0.1)
    p.add_argument("--edge_drop", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--min_delta", type=float, default=1e-4)
    p.add_argument("--eval_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_cat", action="store_true",
                   help="disable category-aware POI embeddings (for the w/o-category ablation)")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def model_kwargs(args):
    return dict(
        emb_dim=args.emb_dim, dropout=args.dropout, temperature=args.temperature,
        cl_lambdas=tuple(args.cl_lambdas), aug_prob=args.aug_prob,
        edge_drop=args.edge_drop, graph_hidden=args.graph_hidden,
    )


def metrics_from_ranks(ranks: torch.Tensor):
    r = ranks.float()
    n = max(r.numel(), 1)
    m = {}
    for k in KS:
        hit = (r <= k).float()
        m[f"HR@{k}"] = hit.sum().item() / n
        m[f"NDCG@{k}"] = (hit / torch.log2(r + 1.0)).sum().item() / n
    m["MRR"] = (1.0 / r).sum().item() / n
    return m


def format_metrics(m):
    return " | ".join(f"{k} {m[k]:.4f}" for k in METRIC_ORDER if k in m)


@torch.no_grad()
def evaluate(model, loader, device, collect=False):
    model.eval()
    ranks, gates, nneis, slens = [], [], [], []
    for poi_seq, lengths, targets, user_idx, _ in loader:
        poi_seq, lengths = poi_seq.to(device), lengths.to(device)
        targets, user_idx = targets.to(device), user_idx.to(device)
        out = model(poi_seq, lengths, user_idx)
        logits = out["logits"]
        tgt_score = logits.gather(1, targets.unsqueeze(1))
        ranks.append(((logits > tgt_score).sum(1) + 1).cpu())
        if collect:
            nneis.append(out["n_nei"].cpu())
            slens.append(lengths.cpu())
            if out["gate"] is not None:
                gates.append(out["gate"].cpu())
    ranks = torch.cat(ranks)
    metrics = metrics_from_ranks(ranks)
    if not collect:
        return metrics
    return metrics, {
        "ranks": ranks,
        "n_nei": torch.cat(nneis),
        "seq_len": torch.cat(slens),
        "gate": torch.cat(gates) if gates else None,
    }


def group_analysis(info, verbose=True):
    ranks, n_nei, slen, gate = info["ranks"], info["n_nei"], info["seq_len"], info["gate"]
    groups = {
        "out-degree of last POI = 0": n_nei == 0,
        "out-degree 1-5": (n_nei >= 1) & (n_nei <= 5),
        "out-degree > 5": n_nei > 5,
        "history length = 1": slen == 1,
        "history length 2-4": (slen >= 2) & (slen <= 4),
        "history length >= 5": slen >= 5,
    }
    result = {}
    if verbose:
        print("\n---------- Group analysis (test) ----------")
    for name, msk in groups.items():
        cnt = int(msk.sum())
        if cnt == 0:
            continue
        m = metrics_from_ranks(ranks[msk])
        row = {"count": cnt, "HR@5": m["HR@5"], "NDCG@5": m["NDCG@5"], "MRR": m["MRR"]}
        line = f"{name:28s} n={cnt:6d} HR@5 {m['HR@5']:.4f} NDCG@5 {m['NDCG@5']:.4f}"
        if gate is not None:
            g = gate[msk].mean(0).tolist()
            row["gate_seq_graph_trans"] = g
            line += f" | gate[seq,graph,trans] = {g[0]:.3f},{g[1]:.3f},{g[2]:.3f}"
        result[name] = row
        if verbose:
            print(line)
    if gate is not None:
        g = gate.mean(0).tolist()
        result["overall_gate"] = g
        if verbose:
            print(f"{'overall gate':28s} seq {g[0]:.3f} graph {g[1]:.3f} trans {g[2]:.3f}")
    return result


def train_one_epoch(model, loader, optimizer, device, lam_cl, lam_graph, lam_reg):
    model.train()
    agg = {"loss": 0.0, "ce": 0.0, "cl": 0.0, "graph": 0.0, "reg": 0.0}
    n = 0
    for poi_seq, lengths, targets, user_idx, _ in tqdm(loader, desc="Train", leave=False):
        poi_seq, lengths = poi_seq.to(device), lengths.to(device)
        targets, user_idx = targets.to(device), user_idx.to(device)

        optimizer.zero_grad()
        out = model(poi_seq, lengths, user_idx, target=targets)
        ce = F.cross_entropy(out["logits"], targets)
        loss = ce + lam_cl * out["cl_loss"] + lam_reg * out["reg"]
        g_loss = torch.zeros((), device=device)
        if out["graph_logits"] is not None and lam_graph > 0:
            g_loss = F.cross_entropy(out["graph_logits"], targets)
            loss = loss + lam_graph * g_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        bs = poi_seq.size(0)
        n += bs
        agg["loss"] += loss.item() * bs
        agg["ce"] += ce.item() * bs
        agg["cl"] += float(out["cl_loss"].detach()) * bs
        agg["graph"] += float(g_loss.detach()) * bs
        agg["reg"] += float(out["reg"].detach()) * bs
    return {k: v / max(n, 1) for k, v in agg.items()}


def fit(model, train_loader, val_loader, device, args, save_path, lam_cl=None, lam_graph=None):
    lam_cl = args.lambda_cl if lam_cl is None else lam_cl
    lam_graph = args.lambda_graph if lam_graph is None else lam_graph

    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5)
    best_ndcg, best_epoch, patience_left = -1.0, 0, args.patience

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = train_one_epoch(model, train_loader, optimizer, device, lam_cl, lam_graph, args.lambda_reg)
        tr_str = (f"Loss {tr['loss']:.4f} (CE {tr['ce']:.4f} CL {tr['cl']:.4f} "
                  f"G {tr['graph']:.4f} Reg {tr['reg']:.3f})")

        if not ((epoch % args.eval_every == 0) or (epoch == args.epochs)):
            print(f"Epoch {epoch:02d} | {tr_str} | Val skipped | Time {time.time() - t0:.1f}s")
            continue

        val = evaluate(model, val_loader, device)
        print(f"Epoch {epoch:02d} | {tr_str} | LR {optimizer.param_groups[0]['lr']:.2e} | "
              f"Val {format_metrics(val)} | Time {time.time() - t0:.1f}s")
        scheduler.step(val["NDCG@5"])

        cur = val["NDCG@5"]
        if cur > best_ndcg + args.min_delta:
            best_ndcg, best_epoch, patience_left = cur, epoch, args.patience
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                        "best_ndcg": float(best_ndcg),
                        "val_metrics": {k: float(v) for k, v in val.items()},
                        "args": vars(args)}, save_path)
            print(f"  -> Saved best model (NDCG@5={best_ndcg:.4f})")
        else:
            patience_left -= 1
            print(f"  -> No improvement. Patience left: {patience_left}/{args.patience}")
            if patience_left <= 0:
                print(f"\nEarly stopping at epoch {epoch}. Best Val NDCG@5={best_ndcg:.4f} @ {best_epoch}")
                break
    if not os.path.isfile(save_path):
        raise FileNotFoundError(f"No checkpoint at {save_path}.")
    return best_epoch, best_ndcg


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--save_path", type=str, default="best_dcag_l.pt")
    p.add_argument("--result_json", type=str, default=None)
    args = parse_args_with_config(p)

    set_seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device} | seed={args.seed}")

    train_loader, val_loader, test_loader, num_users = get_dataloaders(
        args.data_dir, batch_size=args.batch_size, max_seq_len=args.max_seq_len, use_session_cut=True
    )
    edge_index, edge_attr, edge_count = load_graph(args.graph_dir, device)
    num_pois = load_num_pois(args.data_dir, edge_index)
    print(f"Num POIs: {num_pois} | Users: {num_users} | Edges: {edge_index.size(1)}")

    model = make_model(args, num_pois, num_users, args.data_dir, device)
    model.set_graph(edge_index, edge_attr, edge_count, max_neighbors=args.max_neighbors)
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    best_epoch, best_ndcg = fit(model, train_loader, val_loader, device, args, args.save_path)

    ckpt = torch.load(args.save_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test, info = evaluate(model, test_loader, device, collect=True)

    print("\n========== Final Test (full ranking) ==========")
    print(f"Best epoch: {ckpt.get('epoch', best_epoch)}")
    print(format_metrics(test))
    groups = group_analysis(info)

    if args.result_json:
        with open(args.result_json, "w") as f:
            json.dump({"best_epoch": ckpt.get("epoch", best_epoch), "val": ckpt["val_metrics"],
                       "test": test, "groups": groups, "args": vars(args)}, f, indent=2)
        print(f"Saved results -> {args.result_json}")


if __name__ == "__main__":
    main()