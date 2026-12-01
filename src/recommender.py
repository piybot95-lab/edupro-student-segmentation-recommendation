"""Cluster-aware hybrid course recommender (numpy / pandas only, so the dashboard stays light).

Score of a course for a learner = weighted sum of four min-max normalised components:
  content      learner's own category + level affinity (content-based filtering)
  similar      courses taken by the most similar learners in the same segment (user-based CF)
  cluster_pop  popularity of the course inside the learner's segment
  rating       course rating (rating-weighted relevance)
Courses the learner already took are never recommended.
"""
import numpy as np
import pandas as pd

LEVELS = ["Beginner", "Intermediate", "Advanced"]
COMPONENTS = ["content", "similar", "cluster_pop", "rating"]
DEFAULT_WEIGHTS = {"content": 0.30, "similar": 0.20, "cluster_pop": 0.20, "rating": 0.30}


def _minmax(v, mask):
    out = np.zeros_like(v, dtype=float)
    x = v[mask]
    if x.size and x.max() > x.min():
        out[mask] = (x - x.min()) / (x.max() - x.min())
    return out


class Recommender:
    def __init__(self, courses, tx, learners, n_neighbours=50, alpha=0.5):
        """courses: course table; tx: UserID/CourseID rows used for learning;
        learners: DataFrame with UserID and segment_id (0..K-1)."""
        self.courses = courses.reset_index(drop=True)
        self.cid = self.courses.CourseID.tolist()
        self.cix = {c: i for i, c in enumerate(self.cid)}
        self.users = learners.UserID.tolist()
        self.uix = {u: i for i, u in enumerate(self.users)}
        self.seg = learners.segment_id.values.astype(int)
        self.k_seg = int(self.seg.max()) + 1
        self.n_nb, self.alpha = n_neighbours, alpha

        nU, nC = len(self.users), len(self.cid)
        self.U = np.zeros((nU, nC))
        for u, c in zip(tx.UserID, tx.CourseID):
            if u in self.uix and c in self.cix:
                self.U[self.uix[u], self.cix[c]] = 1.0

        cats = sorted(self.courses.CourseCategory.unique())
        self.cats = cats
        self.cat_of = self.courses.CourseCategory.map({c: i for i, c in enumerate(cats)}).values
        self.lvl_of = self.courses.CourseLevel.map({l: i for i, l in enumerate(LEVELS)}).values
        self.rating = self.courses.CourseRating.values.astype(float)
        self.rating_norm = (self.rating - 1.0) / 4.0

        # per-learner category / level counts
        self.cat_cnt = np.zeros((nU, len(cats)))
        self.lvl_cnt = np.zeros((nU, 3))
        for j in range(nC):
            self.cat_cnt[:, self.cat_of[j]] += self.U[:, j]
            self.lvl_cnt[:, self.lvl_of[j]] += self.U[:, j]

        # learner vectors for "similar learners": enrolments + soft category/level profile
        n = np.maximum(self.U.sum(axis=1, keepdims=True), 1)
        V = np.hstack([self.U, 0.5 * self.cat_cnt / n, 0.5 * self.lvl_cnt / n])
        self.V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

        # segment popularity (share of segment members enrolled in each course)
        self.seg_pop = np.vstack([self.U[self.seg == s].mean(axis=0) if (self.seg == s).any() else np.zeros(nC)
                                  for s in range(self.k_seg)])
        self.seg_size = np.bincount(self.seg, minlength=self.k_seg)

    # ------------------------------------------------------------------ components
    def components(self, uid, exclude_self_in_pop=True):
        i = self.uix[uid]
        seen = self.U[i] > 0
        n = self.U[i].sum()
        # content: smoothed category and level affinity of this learner
        aff_c = (self.cat_cnt[i] + self.alpha) / (n + self.alpha * len(self.cats))
        aff_l = (self.lvl_cnt[i] + self.alpha) / (n + self.alpha * 3)
        content = 0.6 * aff_c[self.cat_of] + 0.4 * aff_l[self.lvl_of]
        # similar learners (same segment), excluding the learner
        members = np.where(self.seg == self.seg[i])[0]
        members = members[members != i]
        sims = self.V[members] @ self.V[i]
        top = np.argsort(-sims)[: self.n_nb]
        similar = (sims[top][:, None] * self.U[members[top]]).sum(axis=0)
        # segment popularity (leave the learner out of their own segment's popularity)
        s = self.seg[i]
        pop = self.seg_pop[s] * self.seg_size[s]
        if exclude_self_in_pop:
            pop = pop - self.U[i]
        pop = pop / max(self.seg_size[s] - (1 if exclude_self_in_pop else 0), 1)
        df = pd.DataFrame({"CourseID": self.cid, "content": content, "similar": similar,
                           "cluster_pop": pop, "rating": self.rating_norm, "seen": seen})
        return df

    def recommend(self, uid, weights=None, n=10, levels=None, categories=None, types=None, min_rating=None):
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        tot = sum(w.values()) or 1.0
        comp = self.components(uid)
        c = self.courses
        ok = ~comp.seen.values
        if levels:
            ok &= c.CourseLevel.isin(levels).values
        if categories:
            ok &= c.CourseCategory.isin(categories).values
        if types:
            ok &= c.CourseType.isin(types).values
        if min_rating is not None:
            ok &= (c.CourseRating >= min_rating).values
        score = np.zeros(len(c))
        for k in COMPONENTS:
            norm = _minmax(comp[k].values, ok)
            comp[k + "_norm"] = norm
            comp[k + "_part"] = w[k] / tot * norm
            score += w[k] / tot * norm
        comp["score"] = np.where(ok, score, -1.0)
        out = pd.concat([c.drop(columns=["CourseID"]), comp], axis=1)
        out = out[ok].sort_values(["score", "CourseRating"], ascending=False, kind="stable").head(n).reset_index(drop=True)
        out["rank"] = np.arange(1, len(out) + 1)
        if out.empty:
            out["reason"] = pd.Series(dtype=object)
            return out
        out["reason"] = out.apply(lambda r: self._reason(r, uid), axis=1)
        return out

    def _reason(self, r, uid):
        i = self.uix[uid]
        parts = {k: r[k + "_part"] for k in COMPONENTS}
        top = sorted(parts, key=parts.get, reverse=True)[:2]
        msgs = []
        for k in top:
            if parts[k] <= 0:
                continue
            if k == "content":
                msgs.append(f"fits your interest in {r.CourseCategory}" if self.cat_cnt[i, self.cats.index(r.CourseCategory)] > 0
                            else f"matches your {r.CourseLevel.lower()} level")
            elif k == "similar":
                msgs.append("taken by learners similar to you")
            elif k == "cluster_pop":
                msgs.append(f"popular in your segment ({r.cluster_pop * 100:.0f}% enrolled)")
            elif k == "rating":
                msgs.append(f"highly rated ({r.CourseRating:.1f}/5)")
        return "; ".join(msgs).capitalize() if msgs else "General suggestion"

    def learning_path(self, uid, weights=None, levels=None, categories=None, types=None, min_rating=None,
                      min_path_rating=3.0):
        """Up to three steps in the category with the best-scoring unseen courses, ordered Beginner -> Advanced.
        Steps with a course rated below `min_path_rating` are skipped so a path never ends on a poor course."""
        floor = max(min_rating or 0.0, min_path_rating)
        recs = self.recommend(uid, weights, n=60, levels=levels, categories=categories, types=types, min_rating=floor)
        if recs.empty:
            return recs, None
        best_cat = recs.head(10).groupby("CourseCategory").score.sum().idxmax()
        pool = recs[recs.CourseCategory == best_cat]
        steps = []
        for lv in LEVELS:
            p = pool[pool.CourseLevel == lv]
            if len(p):
                steps.append(p.iloc[0])
        path = pd.DataFrame(steps).reset_index(drop=True)
        if not path.empty:
            path["step"] = np.arange(1, len(path) + 1)
        return path, best_cat
