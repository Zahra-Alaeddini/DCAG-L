"""
DCAG-L : Dual-View Contextual Graph Learning with Future-Aware Contrastive

Score of candidate c:

  s(c) = h_final^T e_c + b_c                      main (expert-fused representation)
       + [(1-b) W1 h_last + b W2 h_prev](c)       linear transition heads   (strong base, "use_lin")
       + gamma_t * h_trans^T W o_c                dynamic transition        ("use_dyn", own output emb.)
       + gamma_g * s_graph(c)                     candidate-aware graph     ("use_graph")
       + w * log p(c | last)  / b_unseen          explicit transition prior ("use_prior")

  e_c = poi_emb[c] + cat_emb[cat(c)]              category-aware POI embedding ("use_cat")
  h_final = g_s E_s + g_g E_g + g_t E_t           multi-expert gate            ("use_gate")
            (or a concat-MLP when use_gate = False)

Auxiliary objectives (train.py): future-aware 3-view CL ("use_cl"), graph CE, next-category CE,
gate-balance KL.

Leakage protection:
  * The transition graph is built from the TRAIN split only (build_graph.py).
  * A training sample's own transition (last -> target) is inside that graph, so during
    training it is removed from the edge count (leave-one-out). Eval uses the graph as is.
  * POI categories are static POI attributes (taken from all splits' POI table; no labels leak).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EDGE_DIM = 6


def mlp(d_in, d_hid, d_out, dropout=0.0):
    return nn.Sequential(
        nn.Linear(d_in, d_hid),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(d_hid, d_out),
    )


class CandidateGraphReasoner(nn.Module):
    """
    (a) e_tj = MLP[h_vt || h_vj || r_tj];  a_tj = softmax_j(q_t^T k_tj / sqrt(d));  h_nei = sum_j a_tj e_tj
    (b) s_graph(c) = MLP[h_vt || h_c || h_nei || r_tc]  for every candidate c.
    First layer of the scorer is factorised: A[h_vt||h_nei] + B h_c + C r_tc (r_tc via scatter_add);
    candidates without an edge get r = 0 (has_edge = 0) -> fallback path.
    """

    def __init__(self, D, H, edge_dim=EDGE_DIM):
        super().__init__()
        self.D, self.H = D, H
        self.edge_mlp = mlp(2 * D + edge_dim, D, D)
        self.q_proj = nn.Linear(2 * D, D, bias=False)
        self.k_proj = nn.Linear(D, D, bias=False)

        self.sg_ctx = nn.Linear(2 * D, H)
        self.sg_cand = nn.Linear(D, H, bias=False)
        self.sg_edge = nn.Linear(edge_dim, H, bias=False)
        self.sg_out = nn.Linear(H, 1)

    def encode(self, h_last, h_seq, h_nbr, feats, mask):
        B, K, _ = h_nbr.shape
        x = torch.cat([h_last.unsqueeze(1).expand(-1, K, -1), h_nbr, feats], dim=-1)
        e = self.edge_mlp(x)
        q = self.q_proj(torch.cat([h_last, h_seq], dim=-1)).unsqueeze(1)
        k = self.k_proj(e)
        score = ((q * k).sum(-1) / math.sqrt(self.D)).masked_fill(~mask, -1e9)
        a = torch.softmax(score, dim=-1) * mask.float()
        return (a.unsqueeze(-1) * e).sum(1)

    def score_candidates(self, h_last, h_nei, cand_emb, nbr_idx, feats, mask):
        ctx = self.sg_ctx(torch.cat([h_last, h_nei], dim=-1))
        cand = self.sg_cand(cand_emb)
        pre = ctx.unsqueeze(1) + cand.unsqueeze(0)                        # [B,N,H]
        contrib = self.sg_edge(feats) * mask.unsqueeze(-1)
        pre = pre.scatter_add(1, nbr_idx.unsqueeze(-1).expand(-1, -1, self.H), contrib)
        return self.sg_out(F.gelu(pre)).squeeze(-1)                       # [B,N]


class DCAGLocal(nn.Module):
    def __init__(
        self,
        num_pois: int,
        num_users: int,
        num_cats: int = 1,
        emb_dim: int = 64,
        dropout: float = 0.3,
        temperature: float = 0.2,
        cl_lambdas=(1.0, 1.0, 1.0),
        aug_prob: float = 0.1,
        edge_drop: float = 0.1,
        graph_hidden: int = 32,
        use_graph: bool = True,   # candidate-aware graph reasoning (h_nei + s_graph)
        use_dyn: bool = True,     # dynamic transition module
        use_gate: bool = True,    # multi-expert adaptive gate (else concat-MLP fusion)
        use_cl: bool = True,      # future-aware contrastive learning
        use_prior: bool = True,   # explicit transition prior from the graph
        use_cat: bool = True,     # category-aware embeddings + next-category head
        use_lin: bool = True,     # linear transition heads
        fn_aware: bool = True,    # false-negative-aware InfoNCE
    ):
        super().__init__()
        self.num_pois, self.num_users, self.emb_dim = num_pois, num_users, emb_dim
        self.temperature = temperature
        self.cl_lambdas = tuple(cl_lambdas)
        self.aug_prob, self.edge_drop = aug_prob, edge_drop
        self.use_graph, self.use_dyn, self.use_gate = use_graph, use_dyn, use_gate
        self.use_cl, self.use_prior, self.use_cat = use_cl, use_prior, use_cat
        self.use_lin, self.fn_aware = use_lin, fn_aware
        D = emb_dim
        std = D ** -0.5

        self.poi_emb = nn.Embedding(num_pois, D)
        self.user_emb = nn.Embedding(num_users, D)
        nn.init.normal_(self.poi_emb.weight, std=std)
        nn.init.normal_(self.user_emb.weight, std=std)
        self.mask_emb = nn.Parameter(torch.randn(D) * std)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.item_bias = nn.Parameter(torch.zeros(num_pois))

        if use_cat:
            self.cat_emb = nn.Embedding(num_cats, D)
            nn.init.normal_(self.cat_emb.weight, std=std)
            self.cat_head = nn.Linear(D, num_cats)

        if use_graph:
            self.graph = CandidateGraphReasoner(D, graph_hidden)
            self.gamma_g = nn.Parameter(torch.tensor(0.0))

        if use_prior:
            self.w_prior = nn.Parameter(torch.tensor(0.5))
            self.prior_unseen = nn.Parameter(torch.tensor(-3.0))

        if use_dyn:
            self.trans_mlp = mlp(3 * D, 2 * D, D, dropout)
            self.trans_W = nn.Linear(D, D, bias=False)
            self.out_emb = nn.Embedding(num_pois, D)
            nn.init.normal_(self.out_emb.weight, std=std)
            self.gamma_t = nn.Parameter(torch.tensor(0.0))
        elif use_gate:
            self.trans_static = nn.Linear(2 * D, D)

        if use_lin:
            self.head_trans = nn.Linear(D, num_pois, bias=False)
            self.head_trans2 = nn.Linear(D, num_pois, bias=False)
            self.logit_beta = nn.Parameter(torch.tensor(0.25))

        if use_gate:
            self.f_s = mlp(2 * D, D, D, dropout)
            self.f_g = mlp(2 * D, D, D, dropout)
            self.f_t = mlp(D, D, D, dropout)
            self.gate_net = mlp(3 * D, D, 3, dropout)
        else:
            self.fuse = mlp(5 * D, 2 * D, D, dropout)

        if use_cl:
            self.P_s = nn.Linear(D, D)
            self.P_f = nn.Linear(D, D)
            if use_graph:
                self.P_g = nn.Linear(D, D)

        self.log_max_cnt = 1.0
        self.register_buffer("nbr_idx", torch.zeros(num_pois, 1, dtype=torch.long), persistent=False)
        self.register_buffer("nbr_cnt", torch.zeros(num_pois, 1), persistent=False)
        self.register_buffer("nbr_attr", torch.zeros(num_pois, 1, 3), persistent=False)
        self.register_buffer("nbr_mask", torch.zeros(num_pois, 1, dtype=torch.bool), persistent=False)
        self.register_buffer("poi_cats", torch.zeros(num_pois, dtype=torch.long), persistent=False)

    # ------------------------------------------------------------ setup
    @torch.no_grad()
    def set_poi_categories(self, poi_cats):
        self.poi_cats = poi_cats.to(self.poi_emb.weight.device).long()

    @torch.no_grad()
    def set_graph(self, edge_index, edge_attr, edge_count, max_neighbors: int = 128):
        device = self.poi_emb.weight.device
        N, K = self.num_pois, max_neighbors
        src, dst = edge_index[0].cpu().long(), edge_index[1].cpu().long()
        attr, cnt = edge_attr.cpu().float(), edge_count.cpu().float()
        assert int(src.max()) < N and int(dst.max()) < N, "edge index exceeds num_pois"

        order = torch.argsort(cnt, descending=True, stable=True)
        order = order[torch.argsort(src[order], stable=True)]
        src, dst, attr, cnt = src[order], dst[order], attr[order], cnt[order]

        deg = torch.bincount(src, minlength=N)
        start = torch.cumsum(deg, 0) - deg
        pos = torch.arange(src.numel()) - start[src]
        keep = pos < K
        s, p = src[keep], pos[keep]

        nbr_idx = torch.zeros(N, K, dtype=torch.long)
        nbr_cnt = torch.zeros(N, K)
        nbr_attr = torch.zeros(N, K, 3)
        nbr_mask = torch.zeros(N, K, dtype=torch.bool)
        nbr_idx[s, p] = dst[keep]
        nbr_cnt[s, p] = cnt[keep]
        nbr_attr[s, p] = attr[keep]
        nbr_mask[s, p] = True

        self.nbr_idx = nbr_idx.to(device)
        self.nbr_cnt = nbr_cnt.to(device)
        self.nbr_attr = nbr_attr.to(device)
        self.nbr_mask = nbr_mask.to(device)
        self.log_max_cnt = float(math.log1p(float(cnt.max()))) if cnt.numel() else 1.0

    def _table(self):
        t = self.poi_emb.weight
        if self.use_cat:
            t = t + self.cat_emb(self.poi_cats)
        return t

    def _gather_neighbors(self, last_poi, exclude_target=None, edge_drop=0.0):
        idx = self.nbr_idx[last_poi]
        mask = self.nbr_mask[last_poi]
        cnt = self.nbr_cnt[last_poi]
        attr = self.nbr_attr[last_poi]

        if exclude_target is not None:
            hit = mask & (idx == exclude_target.unsqueeze(1))
            cnt = cnt - hit.float()
            mask = mask & (cnt > 0.5)
        if edge_drop > 0.0:
            mask = mask & (torch.rand_like(cnt) > edge_drop)

        cnt = cnt * mask.float()
        prob = cnt / cnt.sum(1, keepdim=True).clamp(min=1.0)
        logc = torch.log1p(cnt) / max(self.log_max_cnt, 1e-6)
        feats = torch.cat(
            [attr, logc.unsqueeze(-1), prob.unsqueeze(-1), mask.float().unsqueeze(-1)], dim=-1
        ) * mask.unsqueeze(-1).float()
        return idx, feats, mask

    def _neighbor_repr(self, h_last, h_seq, nbr_idx, feats, mask, table):
        return self.graph.encode(h_last, h_seq, table[nbr_idx], feats, mask)

    def _prior_logits(self, idx, feats, mask):
        B = idx.size(0)
        lp = torch.log(feats[..., 4] + 1e-6)
        delta = (self.w_prior * lp - self.prior_unseen) * mask.float()
        base = self.prior_unseen.expand(B, self.num_pois)
        return base.scatter_add(1, idx, delta)

    def _seq_encode(self, poi_seq, lengths, table, aug=False):
        x = table[poi_seq]
        if aug and self.aug_prob > 0:
            B, L = poi_seq.shape
            pos = torch.arange(L, device=poi_seq.device).unsqueeze(0)
            is_last = pos == (lengths - 1).unsqueeze(1)
            drop = (torch.rand(B, L, device=poi_seq.device) < self.aug_prob) & ~is_last
            x = torch.where(drop.unsqueeze(-1), self.mask_emb.view(1, 1, -1).expand_as(x), x)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, h = self.gru(packed)
        return h.squeeze(0)

    def _info_nce(self, a, b, targets):
        n = a.size(0)
        sim = a @ b.t() / self.temperature
        if self.fn_aware:
            same = targets.unsqueeze(0) == targets.unsqueeze(1)
            eye = torch.eye(n, dtype=torch.bool, device=a.device)
            sim = sim.masked_fill(same & ~eye, -1e9)
        labels = torch.arange(n, device=a.device)
        return 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.t(), labels))

    def _contrastive(self, poi_seq, lengths, last_poi, h_seq, h_last, target, table):
        zero = h_seq.new_zeros(())
        parts = {"SG": zero, "SF": zero, "GF": zero}
        if poi_seq.size(0) < 2:
            return zero, parts

        l_sg, l_sf, l_gf = self.cl_lambdas
        z_s = F.normalize(self.P_s(self._seq_encode(poi_seq, lengths, table, aug=True)), dim=-1)
        z_f = F.normalize(self.P_f(table[target]), dim=-1)   # future view: train-time only
        parts["SF"] = self._info_nce(z_s, z_f, target)
        total = l_sf * parts["SF"]

        if self.use_graph:
            idx, feats, mask = self._gather_neighbors(last_poi, target, self.edge_drop)
            h_nei_aug = self._neighbor_repr(h_last, h_seq, idx, feats, mask, table)
            valid = mask.any(1).nonzero(as_tuple=False).view(-1)
            if valid.numel() > 1:
                z_g = F.normalize(self.P_g(h_nei_aug[valid]), dim=-1)
                tv = target[valid]
                parts["SG"] = self._info_nce(z_s[valid], z_g, tv)
                parts["GF"] = self._info_nce(z_g, z_f[valid], tv)
                total = total + l_sg * parts["SG"] + l_gf * parts["GF"]
        return total, parts

    def forward(self, poi_seq, lengths, user_idx, target=None):
        B = poi_seq.size(0)
        device = poi_seq.device
        bi = torch.arange(B, device=device)
        last_poi = poi_seq[bi, (lengths - 1).clamp(min=0)]
        prev_poi = poi_seq[bi, (lengths - 2).clamp(min=0)]
        has_prev = (lengths >= 2).float().unsqueeze(-1)
        tgt = target if (self.training and target is not None) else None

        table = self._table()
        h_user = self.user_emb(user_idx)
        h_seq = self._seq_encode(poi_seq, lengths, table)
        h_last = table[last_poi]
        h_prev = table[prev_poi] * has_prev

        idx = feats = mask = None
        n_nei = torch.zeros(B, device=device)
        if self.use_graph or self.use_prior:
            idx, feats, mask = self._gather_neighbors(last_poi, tgt)
            n_nei = mask.sum(1).float()
        h_nei = torch.zeros_like(h_last)
        s_graph = None
        if self.use_graph:
            h_nei = self._neighbor_repr(h_last, h_seq, idx, feats, mask, table)
            s_graph = self.graph.score_candidates(h_last, h_nei, table, idx, feats, mask)

        s_trans, h_trans = None, None
        if self.use_dyn:
            h_trans = self.trans_mlp(torch.cat([h_last, h_prev, h_seq], dim=-1))
            s_trans = self.trans_W(h_trans) @ self.out_emb.weight.t()
        elif self.use_gate:
            h_trans = self.trans_static(torch.cat([h_last, h_prev], dim=-1))

        gate, gate_balance = None, h_seq.new_zeros(())
        if self.use_gate:
            e_s = self.f_s(torch.cat([h_seq, h_user], dim=-1))
            e_g = self.f_g(torch.cat([h_nei, h_last], dim=-1))
            e_t = self.f_t(h_trans)
            gate = torch.softmax(self.gate_net(torch.cat([e_s, e_g, e_t], dim=-1)), dim=-1)
            h_final = gate[:, 0:1] * e_s + gate[:, 1:2] * e_g + gate[:, 2:3] * e_t
            m = gate.mean(0)  # KL(mean gate || uniform): discourages collapse onto one expert
            gate_balance = (m * (m * 3.0).clamp(min=1e-8).log()).sum()
        else:
            h_final = self.fuse(torch.cat([h_user, h_seq, h_last, h_prev, h_nei], dim=-1))
        h_final = self.dropout(h_final)

        logits = h_final @ table.t() + self.item_bias
        if self.use_lin:
            b = torch.sigmoid(self.logit_beta)
            logits = logits + (1 - b) * self.head_trans(h_last) + b * self.head_trans2(h_prev)
        if s_trans is not None:
            logits = logits + self.gamma_t * s_trans
        if s_graph is not None:
            logits = logits + self.gamma_g * s_graph
        if self.use_prior:
            logits = logits + self._prior_logits(idx, feats, mask)

        cat_logits = self.cat_head(h_final) if self.use_cat else None

        cl_loss, cl_parts = h_seq.new_zeros(()), {}
        if self.use_cl and tgt is not None:
            cl_loss, cl_parts = self._contrastive(poi_seq, lengths, last_poi, h_seq, h_last, tgt, table)

        reg = h_user.pow(2).sum(-1).mean() + h_last.pow(2).sum(-1).mean()

        return {
            "logits": logits,
            "graph_logits": s_graph,
            "cat_logits": cat_logits,
            "cl_loss": cl_loss,
            "cl_parts": cl_parts,
            "gate_balance": gate_balance,
            "reg": reg,
            "gate": gate,
            "n_nei": n_nei,
        }
