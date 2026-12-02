"""Stage 3 (proposal 4.5): one-to-one matching inside one wave, and its evaluation on true preferences.

A wave is a two-sided market: men (rows, index a) and women (columns, index b). `avail[a, b]` marks the pairs
that met. Two algorithms run on predictions:
  * hungarian:  maximum-weight matching on P(match) (Kuhn 1955); a pair below tau is left unmatched;
  * deferred acceptance (Gale & Shapley 1962), from each side: preference lists from P(dec) in each person's own
    direction; a partner is acceptable when P(dec) >= theta.
The result is scored on true preferences (proposal 5.5): a partner is truly acceptable when the person said yes
(dec = 1), and truly ranked by the "like" rating given after the date.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

Pairs = list[tuple[int, int]]                    # (man a, woman b)


def hungarian(w: np.ndarray, avail: np.ndarray, tau: float = 0.0) -> Pairs:
    """Maximum-weight matching; pairs not available or with weight < tau stay unmatched."""
    W = np.where(avail & (w >= tau), w, 0.0)
    r, c = linear_sum_assignment(W, maximize=True)
    return [(int(a), int(b)) for a, b in zip(r, c) if W[a, b] > 0]


def deferred_acceptance(s_prop: np.ndarray, s_recv: np.ndarray, acc_prop: np.ndarray, acc_recv: np.ndarray) -> Pairs:
    """Proposer-optimal stable matching. s_prop[p, q]: how much proposer p wants q; s_recv[q, p]: how much q wants p.
    acc_*: acceptability in the same layout. Ties break by index (stable sort). Returns (proposer, receiver)."""
    n_p, n_q = s_prop.shape
    lists = [[int(q) for q in np.argsort(-s_prop[p], kind="stable") if acc_prop[p, q]] for p in range(n_p)]
    nxt, held = [0] * n_p, [-1] * n_q
    free = list(range(n_p))
    while free:
        p = free.pop()
        while nxt[p] < len(lists[p]):
            q = lists[p][nxt[p]]
            nxt[p] += 1
            if not acc_recv[q, p]:
                continue
            cur = held[q]
            if cur < 0 or s_recv[q, p] > s_recv[q, cur]:
                held[q] = p
                if cur >= 0:
                    free.append(cur)
                break
    return [(held[q], q) for q in range(n_q) if held[q] >= 0]


def da_men(p_mw, p_wm, avail, theta: float) -> Pairs:
    """Men propose. Every matrix is man x woman: p_mw[a, b] = P(a says yes to b), p_wm[a, b] = P(b says yes to a)."""
    return deferred_acceptance(p_mw, p_wm.T, avail & (p_mw >= theta), (avail & (p_wm >= theta)).T)


def da_women(p_mw, p_wm, avail, theta: float) -> Pairs:
    out = deferred_acceptance(p_wm.T, p_mw, (avail & (p_wm >= theta)).T, avail & (p_mw >= theta))
    return [(a, b) for b, a in out]


def random_matching(avail: np.ndarray, rng) -> Pairs:
    """A uniformly random maximum-cardinality matching among the pairs that met (the 'random' reference)."""
    return hungarian(np.where(avail, 1.0 + rng.random(avail.shape), 0.0), avail)


def evaluate(pairs: Pairs, t: dict) -> dict:
    """Score a matching on true preferences. t holds man x woman matrices: like_mw, like_wm (woman's rating of the
    man, same layout), dec_mw, dec_wm, match, avail."""
    like_mw, like_wm = np.nan_to_num(t["like_mw"]), np.nan_to_num(t["like_wm"])
    avail = t["avail"]
    n_m, n_w = avail.shape
    mu_m, mu_w = np.full(n_m, -1), np.full(n_w, -1)
    for a, b in pairs:
        mu_m[a], mu_w[b] = b, a
    true_m = int(sum(t["match"][a, b] for a, b in pairs))
    wm = float(sum(like_mw[a, b] for a, b in pairs))
    ww = float(sum(like_wm[a, b] for a, b in pairs))
    # rank of the partner in each person's own like ordering (1 = best liked among the partners they met)
    ranks = []
    for a, b in pairs:
        ranks.append(rankdata(-like_mw[a, avail[a]])[np.flatnonzero(avail[a]).tolist().index(b)])
        ranks.append(rankdata(-like_wm[avail[:, b], b])[np.flatnonzero(avail[:, b]).tolist().index(a)])
    # blocking pair: both said yes, each likes the other more than the current partner (or has none)
    mutual = avail & (t["dec_mw"] == 1) & (t["dec_wm"] == 1)
    blocking, in_block = 0, set()
    for a, b in zip(*np.nonzero(mutual)):
        if mu_m[a] == b:
            continue
        a_wants = mu_m[a] < 0 or like_mw[a, b] > like_mw[a, mu_m[a]]
        b_wants = mu_w[b] < 0 or like_wm[a, b] > like_wm[mu_w[b], b]
        if a_wants and b_wants:
            blocking += 1
            in_block |= {("m", a), ("w", b)}
    return {"pairs": len(pairs), "true_matches": true_m, "welfare": wm + ww, "welfare_men": wm,
            "welfare_women": ww, "rank_sum": float(np.sum(ranks)), "ranked": len(ranks), "blocking": blocking,
            "in_blocking": len(in_block), "people": n_m + n_w}


def oracle(t: dict) -> dict[str, Pairs]:
    """The same algorithms run on true preferences: the upper reference for each method."""
    avail, like_mw, like_wm = t["avail"], np.nan_to_num(t["like_mw"]), np.nan_to_num(t["like_wm"])
    w = t["match"] + (like_mw + like_wm) / 40.0                     # true matches first, then mutual liking
    acc_m, acc_w = avail & (t["dec_mw"] == 1), (avail & (t["dec_wm"] == 1)).T
    dm = deferred_acceptance(like_mw, like_wm.T, acc_m, acc_w)
    dw = deferred_acceptance(like_wm.T, like_mw, acc_w, acc_m)
    return {"hungarian": hungarian(w, avail), "da_men": dm, "da_women": [(a, b) for b, a in dw]}
