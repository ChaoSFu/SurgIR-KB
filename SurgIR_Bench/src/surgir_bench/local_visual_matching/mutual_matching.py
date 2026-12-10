"""Coverage-aware mutual nearest-neighbour matching, single-pair numpy reference (protocol section 8, S01).

The batched torch implementation used in the runs is matching_v2 (corr "mutual"); this module states the formula for
one query / reference pair and serves as the reference implementation in the tests:
  NN_q(i) = argmax_{j in T_p} A_qr[i, j]      NN_p(j) = argmax_{i in T_q} A_rq[i, j]      (ties: lowest index)
  (i, j) mutual iff NN_q(i) = j and NN_p(j) = i (a one-to-one partial matching)
  S_q = sum_i w_i mut_i A_qr[i, NN_q(i)] / sum_i w_i       S_r = sum_j w_j mut_j A_rq[NN_p(j), j] / sum_j w_j
  score = (S_q + S_r) / 2; non-mutual patches contribute the neutral value 0
  coverage = ((sum_i w_i mut_i) / sum_i w_i + (sum_j w_j mut_j) / sum_j w_j) / 2
"""
from __future__ import annotations

import numpy as np


def mutual_pairs(Aqr: np.ndarray, Arq: np.ndarray, tq: np.ndarray, tp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Mq = np.where(tp[None, :], Aqr, -np.inf)
    nnq = Mq.argmax(axis=1)
    Mp = np.where(tq[:, None], Arq, -np.inf)
    nnp = Mp.argmax(axis=0)
    mut_q = (nnp[nnq] == np.arange(Aqr.shape[0])) & tq
    mut_p = (nnq[nnp] == np.arange(Aqr.shape[1])) & tp
    return nnq, nnp, mut_q, mut_p


def mutual_score(Aqr: np.ndarray, Arq: np.ndarray, wq: np.ndarray, tq: np.ndarray, wp: np.ndarray, tp: np.ndarray) -> dict:
    nnq, nnp, mut_q, mut_p = mutual_pairs(Aqr, Arq, tq, tp)
    cq = np.where(mut_q, Aqr[np.arange(len(nnq)), nnq], 0.0)
    cp = np.where(mut_p, Arq[nnp, np.arange(len(nnp))], 0.0)
    Sq = float((wq * cq).sum() / max(wq.sum(), 1e-12))
    Sr = float((wp * cp).sum() / max(wp.sum(), 1e-12))
    cov = 0.5 * (float((wq * mut_q).sum() / max(wq.sum(), 1e-12)) + float((wp * mut_p).sum() / max(wp.sum(), 1e-12)))
    return {"score": 0.5 * (Sq + Sr), "coverage": cov, "mutual_count": int(mut_q.sum()), "patch": cq,
            "pairs": [(int(i), int(nnq[i])) for i in np.nonzero(mut_q)[0]]}
