"""Symmetric nearest-neighbour patch-set matching (standard bidirectional baseline; no claim of novelty).

For a query patch set Q = {q_i} and a reference patch set P = {p_j} (L2-normalised tokens), A[i, j] = q_i . p_j:
  S_qr = mean_i max_j A[i, j]      S_rq = mean_j max_i A[i, j]      S_local = (S_qr + S_rq) / 2
Uniform matching uses every token; foreground matching restricts i to the query's kept patches and j to the
reference's kept patches (both the max and the mean). Both variants come from the same similarity block, so the
foreground variant reuses the uniform features (no second encoding).

Computation is chunked over queries and references (the full query x reference x token x token tensor is never
materialised); every pair's numbers depend only on that pair, so the chunking does not change any result (tests).
"""
from __future__ import annotations

import numpy as np


def _masked_mean(x, w):
    return (x * w).sum(dim=-1) / w.sum(dim=-1).clamp_min(1.0)


def match_block(torch, Q, P, qkeep, pkeep) -> dict:
    """Q [nq, m, d], P [nb, n, d] (torch, same device), qkeep [nq, m] bool, pkeep [nb, n] bool -> dict of [nq, nb]."""
    nq, m, d = Q.shape
    nb, n, _ = P.shape
    A = (Q.reshape(nq * m, d) @ P.reshape(nb * n, d).T).reshape(nq, m, nb, n)
    neg = torch.tensor(float("-inf"), device=A.device, dtype=A.dtype)
    out = {}
    out["qr_u"] = A.amax(dim=3).mean(dim=1)                                 # [nq, nb]
    out["rq_u"] = A.amax(dim=1).mean(dim=2)                                 # [nq, nb]
    pk = pkeep[None, None, :, :]
    row = torch.where(pk, A, neg).amax(dim=3)                               # [nq, m, nb]
    out["qr_f"] = _masked_mean(row.permute(0, 2, 1), qkeep[:, None, :].to(A.dtype))
    qk = qkeep[:, :, None, None]
    col = torch.where(qk, A, neg).amax(dim=1)                               # [nq, nb, n]
    out["rq_f"] = _masked_mean(col, pkeep[None, :, :].to(A.dtype))
    return out


def match_all(torch, dev, Qtok: np.ndarray, Ptok: np.ndarray, qkeep: np.ndarray, pkeep: np.ndarray, pairs: np.ndarray | None = None,
              q_chunk: int = 8, p_chunk: int = 64) -> dict[str, np.ndarray]:
    """Numpy in / out. pairs: optional [nq, np] bool of the pairs needed (others are left NaN; a block is computed when any
    of its pairs is needed). -> {"qr_u", "rq_u", "qr_f", "rq_f"} each [nq, np] float64."""
    nq, npn = Qtok.shape[0], Ptok.shape[0]
    res = {k: np.full((nq, npn), np.nan) for k in ("qr_u", "rq_u", "qr_f", "rq_f")}
    for b0 in range(0, npn, p_chunk):
        P = torch.from_numpy(np.ascontiguousarray(Ptok[b0:b0 + p_chunk])).to(dev)
        pk = torch.from_numpy(pkeep[b0:b0 + p_chunk]).to(dev)
        for q0 in range(0, nq, q_chunk):
            if pairs is not None and not pairs[q0:q0 + q_chunk, b0:b0 + p_chunk].any():
                continue
            Q = torch.from_numpy(np.ascontiguousarray(Qtok[q0:q0 + q_chunk])).to(dev)
            qk = torch.from_numpy(qkeep[q0:q0 + q_chunk]).to(dev)
            with torch.no_grad():
                o = match_block(torch, Q, P, qk, pk)
            for k, v in o.items():
                res[k][q0:q0 + q_chunk, b0:b0 + p_chunk] = v.float().cpu().numpy().astype(np.float64)
    if pairs is not None:
        for k in res:
            res[k][~pairs] = np.nan
    return res


def symmetric(qr: np.ndarray, rq: np.ndarray) -> np.ndarray:
    return 0.5 * (qr + rq)


def correspondences(Qt: np.ndarray, Pt: np.ndarray, qkeep: np.ndarray | None = None, pkeep: np.ndarray | None = None) -> dict:
    """One query / reference pair (numpy, for the visualisation): per query patch its nearest reference patch and the
    similarity, mutual nearest neighbours."""
    A = Qt @ Pt.T
    if pkeep is not None:
        A = np.where(pkeep[None, :], A, -np.inf)
    if qkeep is not None:
        A = np.where(qkeep[:, None], A, -np.inf)
    nn_q = A.argmax(axis=1)
    nn_p = A.argmax(axis=0)
    best = A.max(axis=1)
    mutual = [(i, int(nn_q[i])) for i in range(A.shape[0]) if np.isfinite(best[i]) and nn_p[nn_q[i]] == i]
    return {"nn": nn_q, "sim": best, "mutual": mutual}
