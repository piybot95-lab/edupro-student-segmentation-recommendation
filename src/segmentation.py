"""Step 3-4: preprocessing, K-Means / hierarchical clustering, model selection and validation."""
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.stats import chi2_contingency, f_oneway
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, silhouette_samples, davies_bouldin_score,
                             calinski_harabasz_score, adjusted_rand_score)
from sklearn.preprocessing import StandardScaler
from config import *

SEGMENT_ORDER = ["Power Learners", "Premium Starters", "Free-Tier Browsers"]


def scale(f, cols=CLUSTER_FEATURES, scaler=None):
    scaler = scaler or StandardScaler().fit(f[cols])
    return scaler.transform(f[cols]), scaler


def kmeans(X, k, seed=SEED, n_init=30):
    return KMeans(k, n_init=n_init, random_state=seed).fit(X)


def ward(X, k):
    Z = linkage(X, method="ward")
    return Z, fcluster(Z, k, criterion="maxclust") - 1


def select_k(X, k_range=K_RANGE, n_boot=20, seed=SEED):
    """Elbow (inertia), silhouette, Davies-Bouldin, Calinski-Harabasz, Ward silhouette and resampling stability."""
    rng = np.random.default_rng(seed)
    rows = []
    Z = linkage(X, method="ward")
    for k in k_range:
        km = kmeans(X, k)
        lab = km.labels_
        hl = fcluster(Z, k, criterion="maxclust") - 1
        aris = []
        for b in range(n_boot):
            idx = rng.choice(len(X), int(0.8 * len(X)), replace=False)
            lb = KMeans(k, n_init=10, random_state=b).fit(X[idx]).labels_
            aris.append(adjusted_rand_score(lab[idx], lb))
        rows.append({"k": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, lab),
                     "davies_bouldin": davies_bouldin_score(X, lab), "calinski_harabasz": calinski_harabasz_score(X, lab),
                     "ward_silhouette": silhouette_score(X, hl), "ari_kmeans_vs_ward": adjusted_rand_score(lab, hl),
                     "stability_ari": float(np.mean(aris)), "min_cluster_pct": float(np.bincount(lab).min() / len(lab) * 100)})
    return pd.DataFrame(rows)


def name_segments(f, labels):
    """Map arbitrary K-Means labels to meaningful, ordered segment names (k = 3)."""
    d = f.assign(c=labels).groupby("c").agg(n=("total_courses", "mean"), paid=("paid_share", "mean"))
    power = d.n.idxmax()
    rest = d.drop(index=power)
    premium = rest.paid.idxmax()
    free = rest.paid.idxmin()
    mapping = {power: 0, premium: 1, free: 2}
    return np.array([mapping[c] for c in labels])


def intra_inter_similarity(X, seg):
    """Mean pairwise cosine similarity inside each segment and between segments (standardised features)."""
    V = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    ids = sorted(set(seg))
    sums = {s: V[seg == s].sum(axis=0) for s in ids}
    cnt = {s: int((seg == s).sum()) for s in ids}
    intra = {s: float((sums[s] @ sums[s] - cnt[s]) / (cnt[s] * (cnt[s] - 1))) for s in ids}
    inter = {}
    for s in ids:
        others = [o for o in ids if o != s]
        inter[s] = float(np.mean([sums[s] @ sums[o] / (cnt[s] * cnt[o]) for o in others]))
    # similarity of each member to its own centroid
    cent = {s: X[seg == s].mean(axis=0) for s in ids}
    C = np.array([cent[s] / np.linalg.norm(cent[s]) for s in ids])
    to_own = {s: float((V[seg == s] @ C[ids.index(s)]).mean()) for s in ids}
    return intra, inter, to_own


def sensitivity(f, labels_main, k=K_CHOSEN):
    """Does adding demographics or categorical encodings improve or change the segmentation?"""
    base = CLUSTER_FEATURES
    sets = {"Chosen: engagement + behaviour + preference": f[base].copy()}
    s2 = f[base].copy(); s2["age"] = f.Age; s2["female"] = (f.Gender == "Female").astype(int)
    sets["Chosen + age + gender"] = s2
    s3 = f[base].copy()
    s3 = s3.join(pd.get_dummies(f.preferred_level, prefix="lvl").astype(int))
    sets["Chosen + preferred level (one-hot)"] = s3
    s4 = f[base].copy().join(pd.get_dummies(f.preferred_category, prefix="cat").astype(int))
    sets["Chosen + preferred category (one-hot)"] = s4
    s5 = f[["log_total_courses", "categories_explored", "avg_courses_per_category", "enrollment_frequency"]].copy()
    sets["Engagement features only"] = s5
    rows = []
    for name, D in sets.items():
        X = StandardScaler().fit_transform(D)
        lab = kmeans(X, k).labels_
        rows.append({"feature_set": name, "n_features": D.shape[1], "silhouette": silhouette_score(X, lab),
                     "ari_vs_chosen": adjusted_rand_score(labels_main, lab)})
    return pd.DataFrame(rows)


def segment_independence_tests(f, seg_col="segment"):
    """Do segments differ in demographics or in the mix of categories / levels they prefer?"""
    out = {}
    groups = [g.Age.values for _, g in f.groupby(seg_col)]
    out["age_anova_p"] = float(f_oneway(*groups).pvalue)
    for name, col in [("gender", "Gender"), ("preferred_category", "preferred_category"),
                      ("preferred_level", "preferred_level"), ("age_band", "age_band")]:
        out[f"{name}_chi2_p"] = float(chi2_contingency(pd.crosstab(f[seg_col], f[col]))[1])
    return out


def pca_coords(X, seed=SEED):
    p = PCA(2, random_state=seed).fit(X)
    return p.transform(X), p.explained_variance_ratio_, p.components_
