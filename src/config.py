"""Shared settings for the EduPro Student Segmentation & Personalised Recommendation project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_FILE = DATA_DIR / "raw" / "EduPro_Online_Platform.xlsx"   # contains e-mail addresses: NOT published
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"

# sanitised tables (no names or e-mail addresses) used by the pipeline and the dashboard
USERS_FILE = DATA_DIR / "users.csv"
COURSES_FILE = DATA_DIR / "courses.csv"
TX_FILE = DATA_DIR / "transactions.csv"

SEED = 42
K_CHOSEN = 3                  # number of learner segments (see paper, section 4.3)
K_RANGE = range(2, 9)
SHRINK_K = 2                  # pseudo-enrolments used to shrink noisy preference features of sparse learners
MIN_EVAL_ENROLMENTS = 3       # learners needed for the hold-out recommendation test
TOP_N = (5, 10)

# features that define a learner segment (z-scored). Demographics are excluded: they do not
# differ between learners and only add noise (see sensitivity analysis in the paper).
CLUSTER_FEATURES = ["log_total_courses", "categories_explored", "avg_courses_per_category",
                    "enrollment_frequency", "avg_spend_per_course", "paid_share",
                    "rating_shrunk", "depth_index_shrunk"]
FEATURE_LABELS = {
    "log_total_courses": "Courses enrolled (log)", "categories_explored": "Categories explored",
    "avg_courses_per_category": "Avg courses per category", "enrollment_frequency": "Enrolments per active month",
    "avg_spend_per_course": "Avg spend per course", "paid_share": "Share of paid courses",
    "rating_shrunk": "Avg rating of courses taken", "depth_index_shrunk": "Learning depth index"}

# default recommender weights (user-adjustable in the dashboard)
DEFAULT_WEIGHTS = {"content": 0.30, "similar": 0.20, "cluster_pop": 0.20, "rating": 0.30}
LEVELS = ["Beginner", "Intermediate", "Advanced"]
