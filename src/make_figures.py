"""Create the figures used in the research paper (saved to outputs/figures)."""
import json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from config import *
import segmentation as S

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .25, "axes.axisbelow": True})
IND, AMB, TEAL, INK, GREY = "#4F46E5", "#F59E0B", "#14B8A6", "#1E293B", "#94A3B8"
SEGC = {"Power Learners": IND, "Premium Starters": AMB, "Free-Tier Browsers": TEAL}
FIG_DIR.mkdir(parents=True, exist_ok=True)
L = pd.read_csv(OUT_DIR / "learners.csv", parse_dates=["first_enrolment", "last_enrolment"])
C = pd.read_csv(COURSES_FILE); T = pd.read_csv(TX_FILE, parse_dates=["TransactionDate"])
P = pd.read_csv(OUT_DIR / "segment_profiles.csv").set_index("segment")
sel = pd.read_csv(OUT_DIR / "cluster_selection.csv"); val = json.load(open(OUT_DIR / "validation.json"))
ev = pd.read_csv(OUT_DIR / "eval_recommender.csv"); plat = json.load(open(OUT_DIR / "platform_stats.json"))
M = T.merge(C, on="CourseID")

# 1 platform overview: enrolments per learner + monthly + category
fig, ax = plt.subplots(1, 3, figsize=(7.6, 3.0), gridspec_kw={"width_ratios": [1.2, 1.1, 1.2]})
pl = L.total_courses.value_counts().sort_index()
ax[0].bar(pl.index, pl.values, color=IND); ax[0].set_xlabel("Courses enrolled"); ax[0].set_ylabel("Learners"); ax[0].set_title("Enrolments per learner", fontsize=9.5, loc="left", fontweight="bold")
mo = M.groupby(M.TransactionDate.dt.month).size(); ax[1].plot(mo.index, mo.values, color=IND, lw=2.5, marker="o", ms=4)
ax[1].set_ylim(0, mo.max() * 1.25); ax[1].set_xlabel("Month (2025)"); ax[1].set_title("Monthly enrolments", fontsize=9.5, loc="left", fontweight="bold")
cs = M.groupby("CourseCategory").size().sort_values(); ax[2].barh(cs.index, cs.values, color="#6366F1"); ax[2].tick_params(axis="y", labelsize=7)
ax[2].set_title("Enrolments by category", fontsize=9.5, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig1_overview.png", dpi=170); plt.close(fig)

# 2 free vs paid + level/rating
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.9))
tp = C.groupby(["CourseCategory", "CourseType"]).size().unstack(fill_value=0).reindex(columns=["Free", "Paid"]).sort_values("Paid")
ax[0].barh(tp.index, tp.Free, color=TEAL, label="Free"); ax[0].barh(tp.index, tp.Paid, left=tp.Free, color=AMB, label="Paid")
ax[0].legend(frameon=False, fontsize=7); ax[0].tick_params(axis="y", labelsize=7); ax[0].set_title("Courses by price type", fontsize=9.5, loc="left", fontweight="bold")
lv = M.CourseLevel.value_counts().reindex(LEVELS); ax[1].bar(lv.index, lv.values, color=["#10B981", "#3B82F6", "#8B5CF6"]); ax[1].set_title("Enrolments by level", fontsize=9.5, loc="left", fontweight="bold")
ax[1].tick_params(axis="x", labelsize=6.5)
ax[2].hist(C.CourseRating, bins=np.arange(1, 5.25, 0.5), color=IND, edgecolor="white"); ax[2].set_xlabel("Course rating"); ax[2].set_title("Course ratings", fontsize=9.5, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig2_catalogue.png", dpi=170); plt.close(fig)

# 3 choosing k
fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.8))
ax[0].plot(sel.k, sel.inertia, marker="o", color=IND, lw=2); ax[0].plot([3], [sel[sel.k == 3].inertia.iloc[0]], "o", ms=11, color=AMB)
ax[0].set_title("Elbow (inertia)", fontsize=9.5, loc="left", fontweight="bold"); ax[0].set_xlabel("k")
ax[1].plot(sel.k, sel.silhouette, marker="o", color=IND, lw=2, label="K-Means"); ax[1].plot(sel.k, sel.ward_silhouette, marker="s", color=TEAL, lw=2, ls=":", label="Ward")
ax[1].plot([3], [sel[sel.k == 3].silhouette.iloc[0]], "o", ms=11, color=AMB); ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("Silhouette", fontsize=9.5, loc="left", fontweight="bold"); ax[1].set_xlabel("k")
ax[2].plot(sel.k, sel.calinski_harabasz, marker="o", color=IND, lw=2); ax[2].plot([3], [sel[sel.k == 3].calinski_harabasz.iloc[0]], "o", ms=11, color=AMB)
ax[2].set_title("Calinski-Harabasz", fontsize=9.5, loc="left", fontweight="bold"); ax[2].set_xlabel("k")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig3_choose_k.png", dpi=170); plt.close(fig)

# 4 PCA map + dendrogram
X, _ = S.scale(L.assign(log_total_courses=np.log1p(L.total_courses), depth_index_shrunk=L.depth_index_shrunk))
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.4), gridspec_kw={"width_ratios": [1.15, 1]})
for s, col in SEGC.items():
    d = L[L.segment == s]; ax[0].scatter(d.pc1, d.pc2, s=6, color=col, alpha=.5, label=f"{s} ({len(d):,})")
ev_ = val["pca_explained_variance"]; ax[0].set_xlabel(f"PC1 ({ev_[0]*100:.0f}% of variance)"); ax[0].set_ylabel(f"PC2 ({ev_[1]*100:.0f}%)")
ax[0].legend(frameon=False, fontsize=7, markerscale=2); ax[0].set_title("Learner map (PCA)", fontsize=9.5, loc="left", fontweight="bold")
Z = linkage(X, method="ward"); dendrogram(Z, truncate_mode="lastp", p=24, ax=ax[1], no_labels=True, color_threshold=Z[-3, 2] - 1e-6, above_threshold_color=GREY)
ax[1].set_title("Hierarchical (Ward) dendrogram", fontsize=9.5, loc="left", fontweight="bold"); ax[1].set_ylabel("Distance"); ax[1].grid(False)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig4_map_dendrogram.png", dpi=170); plt.close(fig)

# 5 segment profiles: radar-like bars of percentile + shares
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
rows = [("Learners", "share_of_learners_pct"), ("Enrolments", "share_of_enrolments_pct"), ("Revenue", "share_of_revenue_pct")]
left = np.zeros(3)
for s, col in SEGC.items():
    v = np.array([P.loc[s, r[1]] for r in rows]); ax[0].barh([r[0] for r in rows], v, left=left, color=col, label=s)
    for i, (x0, w) in enumerate(zip(left, v)): ax[0].text(x0 + w / 2, i, f"{w:.0f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    left += v
ax[0].invert_yaxis(); ax[0].set_xlim(0, 100); ax[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3); ax[0].set_title("Who matters? Shares by segment", fontsize=9.5, loc="left", fontweight="bold")
feats = {"total_courses": "Courses", "categories_explored": "Categories", "enrollment_frequency": "Frequency", "avg_spend_per_course": "Spend/course", "paid_share": "Paid share", "rating_shrunk": "Avg rating"}
x = np.arange(len(feats)); w = 0.26
for i, (s, col) in enumerate(SEGC.items()):
    d = L[L.segment == s]; ax[1].bar(x + (i - 1) * w, [(L[c].rank(pct=True) * 100)[d.index].mean() for c in feats], w, color=col, label=s)
ax[1].set_xticks(x); ax[1].set_xticklabels(feats.values(), rotation=30, ha="right", fontsize=8); ax[1].set_ylabel("Average percentile"); ax[1].set_title("Segment profiles", fontsize=9.5, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig5_segments.png", dpi=170); plt.close(fig)

# 6 category mix by segment + price structure
cm = pd.read_csv(OUT_DIR / "segment_category_mix.csv").set_index("segment"); ps = pd.read_csv(OUT_DIR / "category_paid_structure.csv")
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
im = ax[0].imshow(cm.values, cmap="Purples", aspect="auto"); ax[0].set_xticks(range(cm.shape[1])); ax[0].set_xticklabels(cm.columns, rotation=40, ha="right", fontsize=7)
ax[0].set_yticks(range(3)); ax[0].set_yticklabels(cm.index, fontsize=8); ax[0].grid(False)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]): ax[0].text(j, i, f"{cm.values[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if cm.values[i, j] > 11 else "black")
ax[0].set_title("Category mix (% of segment's enrolments)", fontsize=9.5, loc="left", fontweight="bold")
for s, col in SEGC.items():
    ax[1].scatter(ps.paid_courses_in_category + {"Power Learners": -.06, "Premium Starters": 0, "Free-Tier Browsers": .06}[s], ps[s], color=col, s=28, label=s)
ax[1].set_xlabel("Paid courses in category (of 5)"); ax[1].set_ylabel("% of segment's enrolments"); ax[1].legend(frameon=False, fontsize=7)
ax[1].set_title("Price structure vs category mix", fontsize=9.5, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig6_category_price.png", dpi=170); plt.close(fig)

# 7 recommender precision with CIs + trade-off
e5 = ev[(ev.protocol == "temporal") & (ev.N == 5)].reset_index(drop=True)
fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.6), gridspec_kw={"width_ratios": [1.25, 1]})
y = np.arange(len(e5))[::-1]
ax[0].barh(y, e5.precision * 100, color=[GREY if m.startswith("Random") else IND for m in e5.method],
           xerr=[(e5.precision - e5.precision_lo) * 100, (e5.precision_hi - e5.precision) * 100], error_kw=dict(ecolor="#475569", lw=1, capsize=2))
ax[0].axvline(e5.precision.iloc[0] * 100, color="#EF4444", ls="--", lw=1); ax[0].set_yticks(y); ax[0].set_yticklabels(e5.method, fontsize=7.5)
ax[0].set_xlabel("Precision@5 (%)"); ax[0].set_title("Every method overlaps random", fontsize=9.5, loc="left", fontweight="bold")
for r in e5.itertuples():
    ax[1].scatter(r.avg_rating_top_n, r.precision * 100, s=55, color=GREY if r.method.startswith("Random") else (AMB if r.method == "Hybrid (default weights)" else IND), zorder=3)
    ax[1].annotate(r.method.replace("Hybrid: ", "H: ").replace(" mix", "").replace(" only", "").replace("Hybrid (default weights)", "Hybrid (default)"), (r.avg_rating_top_n, r.precision * 100), fontsize=6, xytext=(3, 3), textcoords="offset points")
ax[1].set_ylim(0, 6.5); ax[1].set_xlabel("Average rating of the top-5"); ax[1].set_ylabel("Precision@5 (%)"); ax[1].set_title("Quality vs precision", fontsize=9.5, loc="left", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig7_recommender_eval.png", dpi=170); plt.close(fig)
print("figures saved")
