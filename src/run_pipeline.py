"""Run the full EduPro analysis and write every table the paper and the dashboard use.

Usage:  python src/run_pipeline.py
(If data/raw/EduPro_Online_Platform.xlsx is present it is sanitised first; otherwise data/*.csv are used.)
"""
import json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster
from sklearn.metrics import silhouette_score, silhouette_samples, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from config import *
import features as F
import segmentation as S
import evaluation as E
import eda_tests as EDA

OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------------ 1. data
if RAW_FILE.exists():
    u, _, c, t = F.load_workbook()
    users, courses, tx = F.sanitise(u, c, t)
    users.to_csv(USERS_FILE, index=False); courses.to_csv(COURSES_FILE, index=False); tx.to_csv(TX_FILE, index=False)
else:
    users, courses = pd.read_csv(USERS_FILE), pd.read_csv(COURSES_FILE)
    tx = pd.read_csv(TX_FILE, parse_dates=["TransactionDate"])
quality = F.validate(users, courses, tx)
json.dump(quality, open(OUT_DIR / "data_quality.json", "w"), indent=2)

# ------------------------------------------------------- 2. learner profiles
f = F.build_features(users, courses, tx)
X, scaler = S.scale(f)

# ---------------------------------------------------- 3. choose k and cluster
sel = S.select_k(X)
sel.to_csv(OUT_DIR / "cluster_selection.csv", index=False)
km = S.kmeans(X, K_CHOSEN)
seg = S.name_segments(f, km.labels_)
f["segment_id"] = seg
f["segment"] = [S.SEGMENT_ORDER[i] for i in seg]
Z, hl = S.ward(X, K_CHOSEN)
f["ward_cluster"] = hl
coords, evr, comps = S.pca_coords(X)
f["pc1"], f["pc2"] = coords[:, 0], coords[:, 1]
S.sensitivity(f, seg).to_csv(OUT_DIR / "sensitivity_feature_sets.csv", index=False)

# ------------------------------------------------------------ 4. validation
intra, inter, to_own = S.intra_inter_similarity(X, seg)
sil_samples = silhouette_samples(X, seg)
val = {
    "k": K_CHOSEN, "silhouette_kmeans": float(silhouette_score(X, seg)),
    "silhouette_ward": float(silhouette_score(X, hl)), "ari_kmeans_vs_ward": float(adjusted_rand_score(seg, hl)),
    "davies_bouldin": float(davies_bouldin_score(X, seg)), "calinski_harabasz": float(calinski_harabasz_score(X, seg)),
    "stability_ari": float(sel[sel.k == K_CHOSEN].stability_ari.iloc[0]),
    "pca_explained_variance": [float(v) for v in evr],
    "segments": {S.SEGMENT_ORDER[i]: {"silhouette": float(sil_samples[seg == i].mean()),
                                      "intra_cluster_similarity": intra[i], "inter_cluster_similarity": inter[i],
                                      "similarity_to_own_centroid": to_own[i]} for i in range(K_CHOSEN)},
    "independence_tests": S.segment_independence_tests(f),
}
json.dump(val, open(OUT_DIR / "validation.json", "w"), indent=2)

# ------------------------------------------------------ 5. segment profiles
prof_cols = ["total_courses", "categories_explored", "avg_courses_per_category", "active_months", "enrollment_frequency",
             "total_spend", "avg_spend_per_course", "paid_share", "avg_rating_enrolled", "depth_index", "Age", "tenure_days"]
prof = f.groupby("segment")[prof_cols].mean().reindex(S.SEGMENT_ORDER)
prof.insert(0, "learners", f.segment.value_counts().reindex(S.SEGMENT_ORDER))
prof.insert(1, "share_of_learners_pct", prof.learners / len(f) * 100)
prof["female_pct"] = f.groupby("segment").Gender.apply(lambda s: (s == "Female").mean() * 100).reindex(S.SEGMENT_ORDER)
prof["segment_revenue"] = f.groupby("segment").total_spend.sum().reindex(S.SEGMENT_ORDER)
prof["share_of_revenue_pct"] = prof.segment_revenue / prof.segment_revenue.sum() * 100
prof["share_of_enrolments_pct"] = f.groupby("segment").total_courses.sum().reindex(S.SEGMENT_ORDER) / f.total_courses.sum() * 100
prof["single_course_learners_pct"] = f.groupby("segment").total_courses.apply(lambda s: (s == 1).mean() * 100).reindex(S.SEGMENT_ORDER)
prof.to_csv(OUT_DIR / "segment_profiles.csv")

m = tx.merge(f[["UserID", "segment"]], on="UserID").merge(courses, on="CourseID")
cat_mix = pd.crosstab(m.segment, m.CourseCategory, normalize="index").reindex(S.SEGMENT_ORDER) * 100
cat_mix.to_csv(OUT_DIR / "segment_category_mix.csv")
lvl_mix = pd.crosstab(m.segment, m.CourseLevel, normalize="index").reindex(S.SEGMENT_ORDER)[LEVELS] * 100
lvl_mix.to_csv(OUT_DIR / "segment_level_mix.csv")
paid_per_cat = courses[courses.CourseType == "Paid"].groupby("CourseCategory").size().reindex(cat_mix.columns, fill_value=0)
price_link = {s: float(np.corrcoef(cat_mix.loc[s].values, paid_per_cat.values)[0, 1]) for s in S.SEGMENT_ORDER}
pd.DataFrame({"paid_courses_in_category": paid_per_cat}).join(cat_mix.T).to_csv(OUT_DIR / "category_paid_structure.csv")
json.dump(price_link, open(OUT_DIR / "category_price_link.json", "w"), indent=2)
top_pref = {s: f[f.segment == s].preferred_category.value_counts(normalize=True).head(3).round(3).to_dict() for s in S.SEGMENT_ORDER}
json.dump(top_pref, open(OUT_DIR / "segment_top_categories.json", "w"), indent=2)

# ------------------------------------------------------- platform statistics
m["month"] = m.TransactionDate.dt.to_period("M").astype(str)
m.groupby("month").agg(enrolments=("TransactionID", "count"), revenue=("Amount", "sum")).to_csv(OUT_DIR / "monthly_enrolments.csv")
cat = m.groupby("CourseCategory").agg(enrolments=("TransactionID", "count"), revenue=("Amount", "sum"),
                                      avg_rating=("CourseRating", "mean"), paid_share=("Amount", lambda s: (s > 0).mean()))
cat.to_csv(OUT_DIR / "category_stats.csv")
cs = courses.merge(m.groupby("CourseID").agg(enrolments=("TransactionID", "count"), revenue=("Amount", "sum")), on="CourseID")
cs.to_csv(OUT_DIR / "course_stats.csv", index=False)
dist = f.total_courses.value_counts().sort_index()
dist.rename("learners").to_csv(OUT_DIR / "enrolments_per_learner.csv")
platform = {
    "learners": int(len(f)), "courses": int(len(courses)), "enrolments": int(len(tx)), "revenue": float(tx.Amount.sum()),
    "free_enrolment_share": float((tx.Amount == 0).mean()), "single_course_learners": int((f.total_courses == 1).sum()),
    "learners_9plus": int((f.total_courses >= 9).sum()), "median_courses": float(f.total_courses.median()),
    "mean_courses": float(f.total_courses.mean()), "avg_rating_enrolled": float(m.CourseRating.mean()),
    "avg_revenue_per_learner": float(f.total_spend.mean()),
}
json.dump(platform, open(OUT_DIR / "platform_stats.json", "w"), indent=2)

json.dump(EDA.run(users, courses, tx, f), open(OUT_DIR / "eda_tests.json", "w"), indent=2)

# ------------------------------------------------- 6. recommender evaluation
evals, summaries = {}, []
for protocol in ["temporal", "leave_last_out"]:
    res, f_eval, rec = E.run(users, courses, tx, protocol)
    summ = E.summarise(res)
    summ.insert(0, "protocol", protocol)
    summaries.append(summ)
    evals[protocol] = res
    if protocol == "temporal":
        by_seg = (res[res.method.isin(["Random (expected)", "Hybrid (default weights)", "Global popularity"]) & (res.N == 5)]
                  .groupby(["segment_id", "method"]).precision.agg(["mean", "count"]).reset_index())
        by_seg["segment"] = by_seg.segment_id.map(dict(enumerate(S.SEGMENT_ORDER)))
        by_seg.to_csv(OUT_DIR / "eval_by_segment.csv", index=False)
        elig = res[res.method == "Hybrid (default weights)"].drop_duplicates("user")
        rel_rating = tx[tx.TransactionDate >= E.CUTOFF].merge(courses, on="CourseID")
        rating_enrolled_test = float(rel_rating[rel_rating.UserID.isin(elig.user)].CourseRating.mean())
evalsum = pd.concat(summaries)
evalsum.to_csv(OUT_DIR / "eval_recommender.csv", index=False)

# --- engagement-lift proxies
t5 = evalsum[(evalsum.protocol == "temporal") & (evalsum.N == 5)].set_index("method")
single = f[f.total_courses == 1]
lift = {
    "avg_rating_top5_hybrid": float(t5.loc["Hybrid (default weights)", "avg_rating_top_n"]),
    "avg_rating_top5_random": float(t5.loc["Random (expected)", "avg_rating_top_n"]),
    "avg_rating_of_actual_later_enrolments": rating_enrolled_test,
    "rating_lift_vs_random_stars": float(t5.loc["Hybrid (default weights)", "avg_rating_top_n"] - t5.loc["Random (expected)", "avg_rating_top_n"]),
    "rating_lift_vs_random_pct": float((t5.loc["Hybrid (default weights)", "avg_rating_top_n"] / t5.loc["Random (expected)", "avg_rating_top_n"] - 1) * 100),
    "precision_lift_vs_popularity_pct": float((t5.loc["Hybrid (default weights)", "precision"] / t5.loc["Global popularity", "precision"] - 1) * 100),
    "precision_lift_vs_random_pct": float(t5.loc["Hybrid (default weights)", "lift_vs_random_pct"]),
    "single_course_learners": int(len(single)), "single_course_learner_share_pct": float(len(single) / len(f) * 100),
    "scenario_second_enrolment_conversion": {str(p): {"extra_enrolments": float(len(single) * p),
                                                      "uplift_pct": float(len(single) * p / len(tx) * 100)} for p in (0.05, 0.10, 0.20)},
}
json.dump(lift, open(OUT_DIR / "engagement_lift_proxy.json", "w"), indent=2)

# ------------------------------------------------------------- 7. save learners
keep = ["UserID", "segment", "segment_id", "Age", "Gender", "age_band", "total_courses", "categories_explored",
        "avg_courses_per_category", "active_months", "enrollment_frequency", "tenure_days", "preferred_category",
        "preferred_level", "avg_rating_enrolled", "rating_shrunk", "total_spend", "avg_spend_per_course",
        "paid_share", "paid_courses", "free_courses", "beginner", "intermediate", "advanced", "depth_index",
        "depth_index_shrunk", "diversity_score", "pc1", "pc2", "ward_cluster", "first_enrolment", "last_enrolment"]
f[keep].to_csv(OUT_DIR / "learners.csv", index=False)
pd.DataFrame(scaler.mean_.reshape(1, -1), columns=CLUSTER_FEATURES).assign(stat="mean").to_csv(OUT_DIR / "scaler_means.csv", index=False)
pd.DataFrame(comps, columns=CLUSTER_FEATURES, index=["PC1", "PC2"]).to_csv(OUT_DIR / "pca_loadings.csv")
print("segments:", f.segment.value_counts().to_dict())
print("silhouette", round(val["silhouette_kmeans"], 3), "| ward ARI", round(val["ari_kmeans_vs_ward"], 3))
print(evalsum[(evalsum.protocol == "temporal") & (evalsum.N == 5)][["method", "precision", "lift_vs_random_pct", "avg_rating_top_n"]].round(3).to_string())
print(json.dumps(lift, indent=1)[:900])
