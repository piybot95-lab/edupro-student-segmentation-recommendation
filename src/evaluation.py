"""Step 5: honest offline evaluation of the recommender with strict time-based validation.

Protocol (forward validation): learn only from enrolments BEFORE the cut-off date (clusters, scaler,
popularity, similarity), then check how many of a learner's later enrolments appear in their top-N.
Everything is rebuilt from training data only, so nothing leaks from the test period.
"""
import numpy as np
import pandas as pd
from config import *
from features import build_features
from segmentation import scale, kmeans, name_segments
from recommender import Recommender, COMPONENTS, _minmax

CUTOFF = pd.Timestamp("2025-10-01")
METHODS = {
    "Random (expected)": None,
    "Global popularity": "pop",
    "Rating only": {"rating": 1.0},
    "Content-based only": {"content": 1.0},
    "Similar learners only": {"similar": 1.0},
    "Segment popularity only": {"cluster_pop": 1.0},
    "Hybrid (default weights)": DEFAULT_WEIGHTS,
    "Hybrid: personalised mix": {"content": 0.4, "similar": 0.4, "cluster_pop": 0.1, "rating": 0.1},
    "Hybrid: quality-first mix": {"content": 0.1, "similar": 0.1, "cluster_pop": 0.1, "rating": 0.7},
    "Hybrid: segment-popular mix": {"content": 0.1, "similar": 0.1, "cluster_pop": 0.7, "rating": 0.1},
}


def _prepare(users, courses, tx, cutoff=CUTOFF):
    train = tx[tx.TransactionDate < cutoff]
    test = tx[tx.TransactionDate >= cutoff]
    f = build_features(users[users.UserID.isin(train.UserID)], courses, train)
    X, sc = scale(f)
    km = kmeans(X, K_CHOSEN)
    f["segment_id"] = name_segments(f, km.labels_)
    return train, test, f


def _rank(comp, weights, ok, rng):
    if weights == "pop":
        sc = comp["pop_global"].values.astype(float)
    else:
        w = {k: weights.get(k, 0.0) for k in COMPONENTS}
        tot = sum(w.values())
        sc = sum(w[k] / tot * _minmax(comp[k].values, ok) for k in COMPONENTS if w[k] > 0)
    sc = np.where(ok, sc + rng.random(len(sc)) * 1e-9, -1.0)
    return np.argsort(-sc, kind="stable")


def run(users, courses, tx, protocol="temporal", n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    if protocol == "temporal":
        train, test, f = _prepare(users, courses, tx)
    else:  # leave-last-out for learners with >= MIN_EVAL_ENROLMENTS enrolments
        t = tx.sort_values(["UserID", "TransactionDate", "TransactionID"])
        n = t.groupby("UserID").size()
        elig = n[n >= MIN_EVAL_ENROLMENTS].index
        last = t[t.UserID.isin(elig)].groupby("UserID").tail(1)
        test = last
        train = t.drop(last.index)
        f = build_features(users, courses, train)
        X, sc = scale(f); km = kmeans(X, K_CHOSEN); f["segment_id"] = name_segments(f, km.labels_)
    rec = Recommender(courses, train, f[["UserID", "segment_id"]])
    pop_global = rec.U.sum(axis=0)
    relevant = test.groupby("UserID").CourseID.apply(set)
    eval_users = [u for u in relevant.index if u in rec.uix]
    seg_of = dict(zip(f.UserID, f.segment_id))
    rating = rec.rating

    rows = []
    for u in eval_users:
        comp = rec.components(u)
        comp["pop_global"] = pop_global - rec.U[rec.uix[u]]
        ok = ~comp.seen.values
        rel = np.array([c in relevant[u] for c in rec.cid]) & ok
        n_rel, n_ok = int(rel.sum()), int(ok.sum())
        if n_rel == 0 or n_ok == 0:
            continue
        for mname, w in METHODS.items():
            for N in TOP_N:
                if w is None:
                    prec, rcl = n_rel / n_ok, N / n_ok
                    hit = 1 - np.prod([(1 - n_rel / (n_ok - i)) for i in range(N)]) if n_ok > N else 1.0
                    top = None
                    avg_rating, ncat = float(rating[ok].mean()), float("nan")
                else:
                    order = _rank(comp, w, ok, rng)[:N]
                    h = int(rel[order].sum())
                    prec, rcl, hit = h / N, h / n_rel, float(h > 0)
                    avg_rating = float(rating[order].mean())
                    ncat = len(set(rec.cat_of[order]))
                    top = order
                rows.append({"user": u, "segment_id": seg_of[u], "method": mname, "N": N, "precision": prec,
                             "recall": rcl, "hit": hit, "avg_rating": avg_rating, "n_categories": ncat,
                             "n_relevant": n_rel, "n_unseen": n_ok, "top": None if top is None else tuple(top)})
    res = pd.DataFrame(rows)
    return res, f, rec


def summarise(res, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    out = []
    for N in TOP_N:
        r = res[res.N == N]
        users = r.user.unique()
        piv = {m: r[r.method == m].set_index("user") for m in METHODS}
        base = piv["Random (expected)"].precision.reindex(users).values
        idx = rng.integers(0, len(users), size=(n_boot, len(users)))
        for m in METHODS:
            d = piv[m].reindex(users)
            p = d.precision.values
            boots = p[idx].mean(axis=1)
            diff = (p - base)
            diff_b = diff[idx].mean(axis=1)
            cov = len({c for t in d.top.dropna() for c in t}) / 60 * 100 if m != "Random (expected)" else float("nan")
            out.append({"N": N, "method": m, "learners": len(users), "precision": p.mean(),
                        "precision_lo": np.percentile(boots, 2.5), "precision_hi": np.percentile(boots, 97.5),
                        "recall": d.recall.mean(), "hit_rate": d.hit.mean(),
                        "lift_vs_random_pct": (p.mean() / base.mean() - 1) * 100,
                        "diff_vs_random": diff.mean(), "diff_lo": np.percentile(diff_b, 2.5), "diff_hi": np.percentile(diff_b, 97.5),
                        "avg_rating_top_n": d.avg_rating.mean(), "avg_categories_in_top_n": d.n_categories.mean(),
                        "catalogue_coverage_pct": cov})
    s = pd.DataFrame(out)
    s["significantly_better_than_random"] = (s.diff_lo > 0) & (s.method != "Random (expected)")
    s["significantly_worse_than_random"] = (s.diff_hi < 0) & (s.method != "Random (expected)")
    return s
