"""Step 1-2: load, sanitise, validate the workbook and build learner-level features."""
import re
import numpy as np
import pandas as pd
from config import *


def load_workbook(path=RAW_FILE):
    x = pd.ExcelFile(path)
    users, teachers, courses, tx = (x.parse(s) for s in ["Users", "Teachers", "Courses", "Transactions"])
    return users, teachers, courses, tx


def sanitise(users, courses, tx):
    """Drop personal data (user names, e-mail) and the teacher link; keep what the analysis needs."""
    users = users[["UserID", "Age", "Gender"]].copy()
    courses = courses[["CourseID", "CourseName", "CourseCategory", "CourseType", "CourseLevel",
                       "CoursePrice", "CourseDuration", "CourseRating"]].copy()
    tx = tx[["TransactionID", "UserID", "CourseID", "TransactionDate", "Amount", "PaymentMethod"]].copy()
    tx["TransactionDate"] = pd.to_datetime(tx["TransactionDate"])
    return users, courses, tx


def validate(users, courses, tx):
    """Data-quality report (nothing is silently altered)."""
    m = tx.merge(courses, on="CourseID", how="left")
    name_level_conflicts = courses[
        (courses.CourseName.str.contains("advanced", case=False) & (courses.CourseLevel != "Advanced")) |
        (courses.CourseName.str.contains("beginner", case=False) & (courses.CourseLevel != "Beginner"))
    ].CourseName.tolist()
    dup_names = courses[courses.CourseName.duplicated(keep=False)].CourseName.unique().tolist()
    return {
        "learners": int(len(users)), "courses": int(len(courses)), "enrolments": int(len(tx)),
        "missing_values": int(users.isna().sum().sum() + courses.isna().sum().sum() + tx.isna().sum().sum()),
        "duplicate_transaction_ids": int(tx.TransactionID.duplicated().sum()),
        "duplicate_learner_course_pairs": int(tx.duplicated(["UserID", "CourseID"]).sum()),
        "orphan_learner_ids": int((~tx.UserID.isin(users.UserID)).sum()),
        "orphan_course_ids": int((~tx.CourseID.isin(courses.CourseID)).sum()),
        "learners_without_enrolments": int((~users.UserID.isin(tx.UserID)).sum()),
        "amount_differs_from_course_price": int((~np.isclose(m.Amount, m.CoursePrice)).sum()),
        "free_courses_with_payment": int(((m.CourseType == "Free") & (m.Amount > 0)).sum()),
        "paid_courses_with_zero_amount": int(((m.CourseType == "Paid") & (m.Amount == 0)).sum()),
        "negative_amounts": int((tx.Amount < 0).sum()),
        "date_range": [str(tx.TransactionDate.min().date()), str(tx.TransactionDate.max().date())],
        "age_range": [int(users.Age.min()), int(users.Age.max())],
        "learners_under_18": int((users.Age < 18).sum()),
        "course_titles_conflicting_with_level": name_level_conflicts,
        "duplicate_course_titles": dup_names,
        "paid_courses_priced_under_1": courses[(courses.CourseType == "Paid") & (courses.CoursePrice < 1)].CourseName.tolist(),
    }


def _mode_latest(group, col):
    """Most frequent value of `col`; ties are broken by the most recent enrolment."""
    counts = group[col].value_counts()
    tied = counts[counts == counts.max()].index
    if len(tied) == 1:
        return tied[0]
    recent = group[group[col].isin(tied)].sort_values("TransactionDate")
    return recent[col].iloc[-1]


def build_features(users, courses, tx, shrink_k=SHRINK_K):
    """Aggregate enrolments to one row per learner (the 'learner profile')."""
    m = tx.merge(courses, on="CourseID").merge(users, on="UserID")
    m["month"] = m.TransactionDate.dt.to_period("M")
    m["is_paid"] = (m.Amount > 0).astype(int)
    g = m.groupby("UserID")
    f = pd.DataFrame({
        "total_courses": g.size(),
        "categories_explored": g.CourseCategory.nunique(),
        "active_months": g.month.nunique(),
        "first_enrolment": g.TransactionDate.min(), "last_enrolment": g.TransactionDate.max(),
        "total_spend": g.Amount.sum(), "paid_courses": g.is_paid.sum(),
        "rating_sum": g.CourseRating.sum(),
        "beginner": g.CourseLevel.apply(lambda s: (s == "Beginner").sum()),
        "intermediate": g.CourseLevel.apply(lambda s: (s == "Intermediate").sum()),
        "advanced": g.CourseLevel.apply(lambda s: (s == "Advanced").sum()),
        "preferred_category": g.apply(lambda s: _mode_latest(s, "CourseCategory"), include_groups=False),
        "preferred_level": g.apply(lambda s: _mode_latest(s, "CourseLevel"), include_groups=False),
    })
    f["free_courses"] = f.total_courses - f.paid_courses
    f["avg_courses_per_category"] = f.total_courses / f.categories_explored
    f["enrollment_frequency"] = f.total_courses / f.active_months
    f["tenure_days"] = (f.last_enrolment - f.first_enrolment).dt.days
    f["avg_spend_per_course"] = f.total_spend / f.total_courses
    f["paid_share"] = f.paid_courses / f.total_courses
    f["avg_rating_enrolled"] = f.rating_sum / f.total_courses
    gm = courses.CourseRating.mean()
    # shrink toward the catalogue mean / zero so that a single enrolment cannot define a "preference"
    f["rating_shrunk"] = (f.rating_sum + shrink_k * gm) / (f.total_courses + shrink_k)
    f["depth_index"] = (f.advanced - f.beginner) / f.total_courses              # -1 beginner-only ... +1 advanced-only
    f["depth_index_shrunk"] = (f.advanced - f.beginner) / (f.total_courses + shrink_k)
    f["diversity_score"] = f.categories_explored
    f["log_total_courses"] = np.log1p(f.total_courses)
    f = f.drop(columns=["rating_sum"]).join(users.set_index("UserID"))
    f["age_band"] = pd.cut(f.Age, [14, 17, 21, 25, 30, 35], labels=["15-17", "18-21", "22-25", "26-30", "31-35"]).astype(str)
    return f.reset_index()


if __name__ == "__main__":
    u, t, c, tx = load_workbook()
    u, c, tx = sanitise(u, c, tx)
    u.to_csv(USERS_FILE, index=False); c.to_csv(COURSES_FILE, index=False); tx.to_csv(TX_FILE, index=False)
    q = validate(u, c, tx); print(q)
    f = build_features(u, c, tx); print(f.shape); print(f.head(3).T)
