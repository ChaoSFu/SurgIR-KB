"""Phase 10A+ patch-set matching variants on one similarity block (protocol sections 7.2, 8). Version MATCH_VERSION.

A[i, j] = q_i . p_j (L2-normalised tokens). A variant is (weights, background bias, correspondence):
  weights   uniform  source weight v_i (valid share), targets v_j > 0
            hard     source / target = frozen hard keep (M01)          dilated  source / target = dilated keep (M02)
            soft     source weight w_i = eps v_i + (1 - eps) f_i, targets v_j > 0 (M03)
  bias      bg: query-to-reference uses A - lambda_bg * bg_j (target = reference patch), reference-to-query
            A - lambda_bg * bg_i (target = query patch) (M04)
  corr      nn         0.5 * [wmean_i max_j A_qr + wmean_j max_i A_rq]                  (S00 / M0x)
            mutual     NN_q(i) = argmax_j A_qr[i, j], NN_p(j) = argmax_i A_rq[i, j]; (i, j) mutual iff both hold;
                       S_q = sum_i w_i mut_i A_qr[i, NN_q(i)] / sum_i w_i (non-mutual: neutral 0), S_r alike,
                       score 0.5 (S_q + S_r)                                             (S01)
            geo        A' = A - lambda_geo |u_i - u_j| (forward) or |u_i - (1 - u_j)| (reverse); nn score of each,
                       the better whole-pair direction; only where the block allows geometry (topCam) and both
                       images have a reliable axis, else the plain nn score                (S02)
            geomutual  mutual on the geometry-penalised matrix of the better direction   (S03)
Pairs are independent of the chunking (tests). Ties in argmax: the lowest index.
"""
from __future__ import annotations

import numpy as np

MATCH_VERSION = "mv2_v1"
SPECS = {"S00": ("uniform", False, "nn"), "M01": ("hard", False, "nn"), "M02": ("dilated", False, "nn"),
         "M03": ("soft", False, "nn"), "M04": ("soft", True, "nn"), "S01": ("uniform", False, "mutual"),
         "S02": ("uniform", False, "geo"), "S03": ("uniform", False, "geomutual")}
INFO_KEYS = ("v", "keep_hard", "keep_dilated", "w_soft", "bg", "u", "geo", "core")


def spec_of(name: str) -> tuple[str, bool, str]:
    if name in SPECS:
        return SPECS[name]
    w, b, c = name.split("|")                              # chain variants: "soft|bg|mutual"
    return w, b == "bg", c


def _weights(info: dict, scheme: str):
    if scheme == "uniform":
        return info["v"], info["v"] > 0
    if scheme == "hard":
        k = info["keep_hard"]
        return k.to(info["v"].dtype), k
    if scheme == "dilated":
        k = info["keep_dilated"]
        return k.to(info["v"].dtype), k
    if scheme == "soft":
        return info["w_soft"], info["v"] > 0
    raise ValueError(scheme)


def _wmean(x, w):
    return (x * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1e-12)


def _nn(torch, Aqr, Arq, wq, tq, wp, tp, need_patch=False):
    neg = torch.tensor(float("-inf"), device=Aqr.device, dtype=Aqr.dtype)
    row = torch.where(tp[None, None, :, :], Aqr, neg).amax(dim=3)            # [nq, m, nb]
    col = torch.where(tq[:, :, None, None], Arq, neg).amax(dim=1)            # [nq, nb, n]
    rowp = row.permute(0, 2, 1)                                               # [nq, nb, m]
    qr = _wmean(rowp, wq[:, None, :])
    rq = _wmean(col, wp[None, :, :])
    return 0.5 * (qr + rq), (rowp if need_patch else None)


def _mutual(torch, Aqr, Arq, wq, tq, wp, tp, need_patch=False):
    neg = torch.tensor(float("-inf"), device=Aqr.device, dtype=Aqr.dtype)
    Mq = torch.where(tp[None, None, :, :], Aqr, neg)
    a, nnq = Mq.amax(dim=3), Mq.argmax(dim=3)                                # [nq, m, nb]
    del Mq
    Mp = torch.where(tq[:, :, None, None], Arq, neg)
    b, nnp = Mp.amax(dim=1), Mp.argmax(dim=1)                                # [nq, nb, n]
    del Mp
    nnq_t = nnq.permute(0, 2, 1)                                             # [nq, nb, m]
    m = nnq_t.shape[2]
    back = torch.gather(nnp, 2, nnq_t)                                       # nnp[q, b, nnq[q, i, b]]
    mut_q = (back == torch.arange(m, device=Aqr.device)[None, None, :]) & tq[:, None, :]
    fwd = torch.gather(nnq_t, 2, nnp)                                        # nnq[q, nnp[q, b, j], b]
    mut_p = (fwd == torch.arange(nnp.shape[2], device=Aqr.device)[None, None, :]) & tp[None, :, :]
    ap = a.permute(0, 2, 1)
    zero = torch.zeros((), device=Aqr.device, dtype=Aqr.dtype)
    cq = torch.where(mut_q, ap, zero)
    cp = torch.where(mut_p, b, zero)
    Sq = _wmean(cq, wq[:, None, :])
    Sr = _wmean(cp, wp[None, :, :])
    cov = 0.5 * (_wmean(mut_q.to(Aqr.dtype), wq[:, None, :]) + _wmean(mut_p.to(Aqr.dtype), wp[None, :, :]))
    extra = {"mutual_count": mut_q.sum(dim=2).to(Aqr.dtype), "coverage": cov,
             "mutual_only_mean": (cq.sum(dim=2) / mut_q.sum(dim=2).clamp_min(1).to(Aqr.dtype))}
    return 0.5 * (Sq + Sr), (cq if need_patch else None), extra


def variant_block(torch, A, qi: dict, pi: dict, name: str, lam_bg: float, lam_geo: float, geo_view: bool,
                  need_patch: bool = False, diag: bool = False) -> dict:
    """A [nq, m, nb, n]; qi / pi: per-image tensors (INFO_KEYS; per-patch [nq, m] / [nb, n], 'geo' [nq] / [nb] bool).
    -> {"score": [nq, nb], optional "patch": [nq, nb, m] query-side contributions, diagnostics}."""
    scheme, bias, corr = spec_of(name)
    wq, tq = _weights(qi, scheme)
    wp, tp = _weights(pi, scheme)
    Aqr = A - lam_bg * pi["bg"][None, None, :, :] if bias else A
    Arq = A - lam_bg * qi["bg"][:, :, None, None] if bias else A
    base = "mutual" if corr in ("mutual", "geomutual") else "nn"

    def run(X, Y):
        if base == "nn":
            s, p = _nn(torch, X, Y, wq, tq, wp, tp, need_patch)
            return s, p, {}
        return _mutual(torch, X, Y, wq, tq, wp, tp, need_patch)

    out = {}
    s0, p0, e0 = run(Aqr, Arq)
    if corr in ("geo", "geomutual") and geo_view:
        active = qi["geo"][:, None] & pi["geo"][None, :]                      # [nq, nb]
        if bool(active.any()):
            uq = qi["u"][:, :, None, None]
            best, bp, be, bdir = None, None, None, None
            for d, up in enumerate((pi["u"], 1.0 - pi["u"])):
                G = lam_geo * (uq - up[None, None, :, :]).abs()
                s, p, e = run(Aqr - G, Arq - G)
                del G
                if best is None:
                    best, bp, be, bdir = s, p, e, torch.zeros_like(s, dtype=torch.int64)
                else:
                    better = s > best
                    bdir = torch.where(better, torch.ones_like(bdir), bdir)
                    if p is not None:
                        bp = torch.where(better[:, :, None], p, bp)
                    be = {k: torch.where(better, e[k], be[k]) for k in be}
                    best = torch.where(better, s, best)
            out["score"] = torch.where(active, best, s0)
            out["direction"] = torch.where(active, bdir, torch.full_like(bdir, -1))
            if need_patch:
                out["patch"] = torch.where(active[:, :, None], bp, p0)
            for k in e0:
                out[k] = torch.where(active, be[k], e0[k])
            if diag:
                out.update(_cross_region(torch, A, qi, pi, out["direction"], lam_geo, tp))
        else:
            out["score"], out["direction"] = s0, torch.full(s0.shape, -1, dtype=torch.int64, device=s0.device)
            if need_patch:
                out["patch"] = p0
            out.update(e0)
    else:
        out["score"] = s0
        if need_patch:
            out["patch"] = p0
        out.update(e0)
    if diag and corr == "nn" and scheme == "uniform" and not bias:
        out["nn_distinct_share"] = _distinct(torch, A, tq, tp)
    return out


def _distinct(torch, A, tq, tp):
    """Per pair: number of distinct nearest reference patches / number of valid query patches (1 = one-to-one)."""
    neg = torch.tensor(float("-inf"), device=A.device, dtype=A.dtype)
    nnq = torch.where(tp[None, None, :, :], A, neg).argmax(dim=3).permute(0, 2, 1)     # [nq, nb, m]
    big = A.shape[3] + 1
    x = torch.where(tq[:, None, :], nnq, torch.full_like(nnq, big))
    s, _ = torch.sort(x, dim=2)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, :, 1:] = s[:, :, 1:] != s[:, :, :-1]
    distinct = (new & (s != big)).sum(dim=2).to(A.dtype)
    return distinct / tq.sum(dim=1).clamp_min(1).to(A.dtype)[:, None]


def _cross_region(torch, A, qi, pi, direction, lam_geo, tp, thr: float = 0.25):
    """Share of query core patches whose nearest reference patch lies > thr apart along the axis (direction of the
    pair; plain NN and geometry NN). NaN where geometry is inactive."""
    neg = torch.tensor(float("-inf"), device=A.device, dtype=A.dtype)
    core = qi["core"]                                                        # [nq, m] bool
    res = {}
    uq = qi["u"]
    for tag in ("plain", "geo"):
        acc = torch.full(direction.shape, float("nan"), device=A.device, dtype=A.dtype)
        for d, up in enumerate((pi["u"], 1.0 - pi["u"])):
            X = A if tag == "plain" else A - lam_geo * (uq[:, :, None, None] - up[None, None, :, :]).abs()
            nn = torch.where(tp[None, None, :, :], X, neg).argmax(dim=3)                 # [nq, m, nb]
            unn = torch.gather(up.T[None, :, :].expand(nn.shape[0], -1, -1), 1, nn)      # u of the target [nq, m, nb]
            far = ((uq[:, :, None] - unn).abs() > thr) & core[:, :, None]
            share = far.sum(dim=1).to(A.dtype) / core.sum(dim=1).clamp_min(1).to(A.dtype)[:, None]
            acc = torch.where(direction == d, share, acc)
        res[f"cross_region_{tag}"] = acc
    return res


def info_tensors(torch, dev, rows: np.ndarray, store: dict) -> dict:
    """Slice the per-image arrays of `store` (numpy, INFO_KEYS) to torch tensors on dev."""
    out = {}
    for k in INFO_KEYS:
        x = store[k][rows]
        if x.dtype == np.float64:
            x = x.astype(np.float32)
        out[k] = torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    return out


def match_variants(torch, dev, Qtok: np.ndarray, Ptok, qstore: dict, pstore: dict, names: list[str], lam_bg: float, lam_geo: float,
                   geo_view: bool, q_chunk: int = 8, p_chunk: int = 16, diag: bool = True) -> dict[str, np.ndarray]:
    """Numpy in / out over all query x reference pairs. Ptok may be a memory map. -> {name: [nq, np], name+'.'+diag: ...}."""
    nq, npn = Qtok.shape[0], Ptok.shape[0]
    res: dict[str, np.ndarray] = {}
    for b0 in range(0, npn, p_chunk):
        prow = np.arange(b0, min(npn, b0 + p_chunk))
        P = torch.from_numpy(np.ascontiguousarray(Ptok[prow])).to(dev)
        pi = info_tensors(torch, dev, prow, pstore)
        for q0 in range(0, nq, q_chunk):
            qrow = np.arange(q0, min(nq, q0 + q_chunk))
            Q = torch.from_numpy(np.ascontiguousarray(Qtok[qrow])).to(dev)
            qi = info_tensors(torch, dev, qrow, qstore)
            with torch.no_grad():
                nb_, n_, d_ = P.shape
                A = (Q.reshape(-1, d_) @ P.reshape(-1, d_).T).reshape(len(qrow), Q.shape[1], nb_, n_)
                for name in names:
                    o = variant_block(torch, A, qi, pi, name, lam_bg, lam_geo, geo_view, need_patch=False, diag=diag)
                    for k, v in o.items():
                        key = name if k == "score" else f"{name}.{k}"
                        if key not in res:
                            res[key] = np.full((nq, npn), np.nan)
                        res[key][np.ix_(qrow, prow)] = v.float().cpu().numpy().astype(np.float64)
                del A
    return res


def patch_supports(torch, dev, q_tok: np.ndarray, P_tok: np.ndarray, qstore_row: dict, pstore_rows: dict, name: str, lam_bg: float,
                   lam_geo: float, geo_view: bool) -> np.ndarray:
    """One query image against k reference images -> [k, m] query-side contributions (nn: row max; mutual: mutual
    row max or 0), in the pair's chosen direction for geometry variants."""
    Q = torch.from_numpy(np.ascontiguousarray(q_tok[None])).to(dev)
    P = torch.from_numpy(np.ascontiguousarray(P_tok)).to(dev)
    qi = {k: torch.from_numpy(np.ascontiguousarray(v.astype(np.float32) if v.dtype == np.float64 else v)).to(dev) for k, v in qstore_row.items()}
    pi = {k: torch.from_numpy(np.ascontiguousarray(v.astype(np.float32) if v.dtype == np.float64 else v)).to(dev) for k, v in pstore_rows.items()}
    with torch.no_grad():
        A = (Q.reshape(-1, Q.shape[2]) @ P.reshape(-1, P.shape[2]).T).reshape(1, Q.shape[1], P.shape[0], P.shape[1])
        o = variant_block(torch, A, qi, pi, name, lam_bg, lam_geo, geo_view, need_patch=True, diag=False)
    return o["patch"][0].float().cpu().numpy().astype(np.float64), o["score"][0].float().cpu().numpy().astype(np.float64)
