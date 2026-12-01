"""Reproducible EDA tests: how much preference signal is there beyond activity level and price?"""
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, spearmanr, mannwhitneyu
from config import *


def run(users, courses, tx, learners, seed=SEED):
    rng = np.random.default_rng(seed)
    m = tx.merge(courses, on="CourseID").merge(users, on="UserID").sort_values(["UserID", "TransactionDate", "TransactionID"])
    out = {}
    # 1 demographics vs what learners choose (learner-level: category of first enrolment / paid share)
    first = m.groupby("UserID").first()
    out["gender_vs_first_category_p"] = float(chi2_contingency(pd.crosstab(first.Gender, first.CourseCategory))[1])
    out["age_band_vs_first_category_p"] = float(chi2_contingency(pd.crosstab(
        pd.cut(first.Age, [14, 20, 25, 30, 35]), first.CourseCategory))[1])
    out["gender_vs_first_level_p"] = float(chi2_contingency(pd.crosstab(first.Gender, first.CourseLevel))[1])
    out["age_vs_total_courses_spearman"] = float(spearmanr(learners.Age, learners.total_courses)[0])
    f_, mm = learners[learners.Gender == "Female"].total_courses, learners[learners.Gender == "Male"].total_courses
    out["gender_vs_total_courses_p"] = float(mannwhitneyu(f_, mm)[1])
    # 2 level progression: does the next course's level depend on the previous one?
    m["prev_level"] = m.groupby("UserID").CourseLevel.shift()
    mm_ = m.dropna(subset=["prev_level"])
    out["level_transition_p"] = float(chi2_contingency(pd.crosstab(mm_.prev_level, mm_.CourseLevel))[1])
    # 3 same-category consecutive enrolments vs random choice without repeats
    m["prev_cat"] = m.groupby("UserID").CourseCategory.shift()
    obs = float((mm_.assign(pc=m.loc[mm_.index, "prev_cat"]).pipe(lambda d: d.pc == d.CourseCategory)).mean())
    cat_of = courses.CourseCategory.values
    exp_hits, exp_n = 0, 0
    for n in learners.total_courses.values:
        if n < 2:
            continue
        for _ in range(20):
            seq = rng.choice(len(courses), size=n, replace=False)
            exp_hits += int((cat_of[seq[1:]] == cat_of[seq[:-1]]).sum())
            exp_n += n - 1
    out["same_category_consecutive_observed"] = obs
    out["same_category_consecutive_expected_random_no_repeat"] = exp_hits / exp_n
    # 4 seasonality of categories
    out["month_vs_category_p"] = float(chi2_contingency(pd.crosstab(m.TransactionDate.dt.month, m.CourseCategory))[1])
    # 5 do learners have a stable paid-vs-free habit? dispersion of paid share among heavy learners vs chance
    heavy = learners[learners.total_courses >= 9]
    p0 = float(heavy.paid_courses.sum() / heavy.total_courses.sum())
    out["heavy_paid_share_sd_observed"] = float(heavy.paid_share.std())
    out["heavy_paid_share_sd_expected_if_random"] = float(np.sqrt(p0 * (1 - p0) / heavy.total_courses).mean())
    out["heavy_advanced_share_sd_observed"] = float((heavy.advanced / heavy.total_courses).std())
    pa = float(heavy.advanced.sum() / heavy.total_courses.sum())
    out["heavy_advanced_share_sd_expected_if_random"] = float(np.sqrt(pa * (1 - pa) / heavy.total_courses).mean())
    # 6 popularity spread
    pop = tx.groupby("CourseID").size()
    out["course_enrolments_min_max"] = [int(pop.min()), int(pop.max())]
    out["course_enrolments_cv"] = float(pop.std() / pop.mean())
    # 7 ratings vs level / price
    out["rating_by_level"] = courses.groupby("CourseLevel").CourseRating.mean().round(3).to_dict()
    out["rating_by_type"] = courses.groupby("CourseType").CourseRating.mean().round(3).to_dict()
    return out
