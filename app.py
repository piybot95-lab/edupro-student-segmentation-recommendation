"""EduPro | Learner Segmentation & Personalised Course Recommendations - Streamlit dashboard.

Reads the tables written by `python src/run_pipeline.py` (outputs/ and data/) and scores
recommendations live with the same engine used in the offline evaluation (src/recommender.py).
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from recommender import Recommender, DEFAULT_WEIGHTS, COMPONENTS, LEVELS  # noqa: E402

OUT, DATA = ROOT / "outputs", ROOT / "data"
SEGMENTS = ["Power Learners", "Premium Starters", "Free-Tier Browsers"]
SEG_COLOR = {"Power Learners": "#4F46E5", "Premium Starters": "#F59E0B", "Free-Tier Browsers": "#14B8A6"}
SEG_ICON = {"Power Learners": "🚀", "Premium Starters": "💎", "Free-Tier Browsers": "🧭"}
LVL_COLOR = {"Beginner": "#10B981", "Intermediate": "#3B82F6", "Advanced": "#8B5CF6"}
COMP_COLOR = {"content": "#6366F1", "similar": "#06B6D4", "cluster_pop": "#F59E0B", "rating": "#10B981"}
COMP_LABEL = {"content": "Your interests (content)", "similar": "Similar learners", "cluster_pop": "Popular in your segment",
              "rating": "Course rating"}
INK, MUTED, LIGHT, INDIGO = "#1E293B", "#94A3B8", "#E2E8F0", "#4F46E5"
PRESETS = {
    "Balanced (default)": DEFAULT_WEIGHTS,
    "Quality-first": {"content": 0.1, "similar": 0.1, "cluster_pop": 0.1, "rating": 0.7},
    "Personalised": {"content": 0.4, "similar": 0.4, "cluster_pop": 0.1, "rating": 0.1},
    "Popular in my segment": {"content": 0.1, "similar": 0.1, "cluster_pop": 0.7, "rating": 0.1},
}
PRESET_TO_EVAL = {"Balanced (default)": "Hybrid (default weights)", "Quality-first": "Hybrid: quality-first mix",
                  "Personalised": "Hybrid: personalised mix", "Popular in my segment": "Hybrid: segment-popular mix"}

st.set_page_config(page_title="EduPro | Learner Segmentation & Recommendations", page_icon="🎓", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 2rem; max-width: 1320px;}
#MainMenu, footer {visibility: hidden;}
.hero {background: linear-gradient(115deg, #1E1B4B 0%, #3730A3 55%, #6D28D9 100%); border-radius: 16px;
       padding: 26px 32px; margin-bottom: 16px; color: #fff; border-bottom: 4px solid #F59E0B;}
.hero-kicker {font-size: .8rem; letter-spacing: .16em; text-transform: uppercase; color: #FCD34D; font-weight: 700;}
.hero-h1 {font-size: 1.95rem; font-weight: 700; line-height: 1.2; margin: 6px 0 4px 0;}
.hero-sub {font-size: .98rem; opacity: .88; margin-bottom: 12px;}
.hero-tags span {display: inline-block; background: rgba(255,255,255,.14); border-radius: 999px;
                 padding: 4px 14px; margin: 0 8px 6px 0; font-size: .8rem;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #E2E8F0; border-top: 4px solid #4F46E5;
                          padding: 14px 16px; border-radius: 12px; box-shadow: 0 1px 4px rgba(30,27,75,.07);}
[data-testid="stMetricLabel"] {color: #475569;}
[data-testid="stMetricValue"] {font-weight: 700; color: #1E1B4B;}
button[data-baseweb="tab"] {font-weight: 600; padding: 10px 14px;}
h2, h3 {color: #1E1B4B;}
.insight {background: #EEF2FF; border-left: 5px solid #4F46E5; border-radius: 8px; padding: 12px 16px;
          margin: 6px 0 16px 0; color: #1E293B; font-size: .95rem;}
.note {background: #F8FAFC; border-left: 5px solid #94A3B8; border-radius: 8px; padding: 10px 14px;
       margin: 6px 0 12px 0; color: #334155; font-size: .88rem;}
.warn {background: #FFFBEB; border-left: 5px solid #F59E0B; border-radius: 8px; padding: 10px 14px;
       margin: 6px 0 12px 0; color: #422006; font-size: .9rem;}
.badge {display: inline-block; border-radius: 999px; padding: 2px 11px; font-size: .75rem; font-weight: 600;
        color: #fff; margin-right: 6px;}
.rec {border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px; background: #fff;
      box-shadow: 0 1px 4px rgba(30,27,75,.06); border-left: 6px solid #4F46E5;}
.rec-rank {font-size: 1.5rem; font-weight: 800; color: #4F46E5; float: left; width: 46px;}
.rec-title {font-size: 1.05rem; font-weight: 700; color: #1E1B4B;}
.rec-meta {color: #64748B; font-size: .85rem; margin-top: 2px;}
.rec-why {color: #334155; font-size: .88rem; margin-top: 6px;}
.bar-bg {background: #E2E8F0; border-radius: 6px; height: 8px; width: 100%; margin-top: 8px;}
.bar-fg {background: linear-gradient(90deg, #4F46E5, #8B5CF6); border-radius: 6px; height: 8px;}
.profile {border-radius: 14px; padding: 18px 22px; color: #fff; margin-bottom: 14px;}
.step {border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 16px; background: #fff; min-height: 120px;}
.seg-card {border-radius: 14px; padding: 16px 18px; border: 1px solid #E2E8F0; background: #fff; height: 100%;
           box-shadow: 0 1px 4px rgba(30,27,75,.06);}
.footer {text-align: center; color: #64748B; font-size: .8rem; margin-top: 28px;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data
@st.cache_data
def load_all():
    rd = lambda name, **k: pd.read_csv(OUT / name, **k)
    L = rd("learners.csv", parse_dates=["first_enrolment", "last_enrolment"])
    C = pd.read_csv(DATA / "courses.csv")
    T = pd.read_csv(DATA / "transactions.csv", parse_dates=["TransactionDate"])
    pct_cols = {"total_courses": "Courses enrolled", "categories_explored": "Categories explored",
                "enrollment_frequency": "Enrolment frequency", "avg_spend_per_course": "Avg spend / course",
                "paid_share": "Paid share", "rating_shrunk": "Avg rating taken", "depth_index_shrunk": "Learning depth"}
    for col in pct_cols:
        L["pct_" + col] = L[col].rank(pct=True) * 100
    return {"L": L, "C": C, "T": T, "pct_cols": pct_cols,
            "sel": rd("cluster_selection.csv"), "prof": rd("segment_profiles.csv").set_index("segment"),
            "catmix": rd("segment_category_mix.csv").set_index("segment"), "lvlmix": rd("segment_level_mix.csv").set_index("segment"),
            "paid_struct": rd("category_paid_structure.csv"), "ev": rd("eval_recommender.csv"),
            "evseg": rd("eval_by_segment.csv"), "sens": rd("sensitivity_feature_sets.csv"),
            "monthly": rd("monthly_enrolments.csv"), "perlearner": rd("enrolments_per_learner.csv"),
            "catstats": rd("category_stats.csv"), "val": json.loads((OUT / "validation.json").read_text()),
            "lift": json.loads((OUT / "engagement_lift_proxy.json").read_text()),
            "plat": json.loads((OUT / "platform_stats.json").read_text()),
            "quality": json.loads((OUT / "data_quality.json").read_text()),
            "price_link": json.loads((OUT / "category_price_link.json").read_text())}


@st.cache_resource
def get_recommender():
    d = load_all()
    return Recommender(d["C"], d["T"], d["L"][["UserID", "segment_id"]])


D = load_all()
L, C, T, P = D["L"], D["C"], D["T"], D["prof"]
REC = get_recommender()


def render(fig, height=None):
    fig.update_layout(template="plotly_white", font=dict(size=13, color=INK), hoverlabel=dict(bgcolor="white"),
                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=50, b=10))
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig)


def insight(h):
    st.markdown(f'<div class="insight"><b>Insight:</b> {h}</div>', unsafe_allow_html=True)


def note(h):
    st.markdown(f'<div class="note">{h}</div>', unsafe_allow_html=True)


def warn(h):
    st.markdown(f'<div class="warn">{h}</div>', unsafe_allow_html=True)


def badge(text, color):
    return f'<span class="badge" style="background:{color}">{html.escape(str(text))}</span>'


def stars(r):
    k = int(round(r))
    return "★" * k + "☆" * (5 - k)


def csv_button(df, label, name, key):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv", key=key)


def title(text, **extra):
    return dict(text=text, x=0, font=dict(size=15), **extra)


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 🎓 Choose a learner")
st.sidebar.caption("The learner you pick here drives the Profile and Recommendations tabs.")
seg_filter = st.sidebar.selectbox("Segment", ["All segments"] + SEGMENTS)
pool = L if seg_filter == "All segments" else L[L.segment == seg_filter]
pool = pool.sort_values("UserID")
options = pool.UserID.tolist()
labels = {r.UserID: f"{r.UserID} · {int(r.total_courses)} course{'s' if r.total_courses > 1 else ''}" for r in pool.itertuples()}
default_ix = options.index("U00003") if "U00003" in options else 0
uid = st.sidebar.selectbox("Learner (type an ID to search)", options, index=default_ix, format_func=lambda u: labels[u])
me = L[L.UserID == uid].iloc[0]
st.sidebar.markdown(
    f'<div class="profile" style="background:{SEG_COLOR[me.segment]};padding:12px 16px;">'
    f'<div style="font-size:.8rem;opacity:.9">Selected learner</div><div style="font-size:1.2rem;font-weight:700">{uid}</div>'
    f'<div>{SEG_ICON[me.segment]} {me.segment}</div>'
    f'<div style="font-size:.85rem;opacity:.9">{int(me.total_courses)} courses · {int(me.categories_explored)} categories</div></div>',
    unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.caption(f"{len(L):,} learners · {len(C)} courses · {len(T):,} enrolments (2025)")

st.markdown("""
<div class="hero">
  <div class="hero-kicker">EduPro | Learner intelligence</div>
  <div class="hero-h1">Student Segmentation &amp; Personalised Course Recommendations</div>
  <div class="hero-sub">Who our learners are, how they differ, and which course to suggest next</div>
  <div class="hero-tags"><span>3,000 learners</span><span>3 behavioural segments</span><span>60 courses · 12 categories</span>
  <span>Cluster-aware hybrid recommender</span></div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs(["🏠 Overview", "👤 Learner Profile", "🧩 Segments", "🎯 Recommendations", "📊 Model Quality", "📘 Method & Data"])

# ============================================================ OVERVIEW
with tabs[0]:
    plat = D["plat"]
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Learners", f"{plat['learners']:,}")
    k2.metric("Enrolments", f"{plat['enrolments']:,}", f"{plat['mean_courses']:.1f} per learner", delta_color="off")
    k3.metric("Revenue", f"{plat['revenue'] / 1000:,.0f}K", f"{plat['avg_revenue_per_learner']:.0f} per learner", delta_color="off",
              help="Sum of transaction amounts, in the currency of the source data.")
    k4.metric("Learners with ONE course", f"{plat['single_course_learners'] / plat['learners'] * 100:.0f}%",
              f"{plat['single_course_learners']:,} learners", delta_color="off")
    k5.metric("Free enrolments", f"{plat['free_enrolment_share'] * 100:.0f}%", f"avg rating {plat['avg_rating_enrolled']:.2f}", delta_color="off")

    pw = P.loc["Power Learners"]
    insight(f"<b>{pw.share_of_learners_pct:.0f}%</b> of learners (the Power Learners) generate <b>{pw.share_of_enrolments_pct:.0f}%</b> of "
            f"enrolments and <b>{pw.share_of_revenue_pct:.0f}%</b> of revenue, while <b>{plat['single_course_learners'] / plat['learners'] * 100:.0f}%</b> "
            f"of all learners have enrolled in just one course. The biggest opportunity is moving one-course learners to a second enrolment.")
    a, b = st.columns([1.15, 1])
    with a:
        fig = go.Figure()
        rows = [("Learners", "share_of_learners_pct"), ("Enrolments", "share_of_enrolments_pct"), ("Revenue", "share_of_revenue_pct")]
        for s in SEGMENTS:
            fig.add_trace(go.Bar(y=[r[0] for r in rows], x=[P.loc[s, r[1]] for r in rows], orientation="h", name=s,
                                 marker_color=SEG_COLOR[s], text=[f"{P.loc[s, r[1]]:.0f}%" for r in rows], textposition="inside",
                                 hovertemplate=s + ": %{x:.1f}%<extra></extra>"))
        fig.update_xaxes(ticksuffix="%", range=[0, 100])
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(barmode="stack", title=title("Who matters? Share of learners, enrolments and revenue by segment"),
                          legend=dict(orientation="h", y=-0.15))
        render(fig, 360)
    with b:
        pl = D["perlearner"]
        fig = go.Figure(go.Bar(x=pl.iloc[:, 0], y=pl["learners"], marker_color=INDIGO,
                               hovertemplate="%{x} course(s): %{y:,} learners<extra></extra>"))
        fig.update_layout(title=title("Enrolments per learner: two very different groups"), xaxis_title="Courses enrolled",
                          yaxis_title="Learners")
        render(fig, 360)
    c1, c2 = st.columns(2)
    with c1:
        mo = D["monthly"]
        fig = go.Figure(go.Scatter(x=mo.month, y=mo.enrolments, mode="lines+markers", line=dict(color=INDIGO, width=3)))
        fig.update_layout(title=title("Monthly enrolments (steady all year)"), yaxis=dict(rangemode="tozero"))
        render(fig, 320)
    with c2:
        cs = D["catstats"].sort_values("enrolments")
        fig = go.Figure(go.Bar(y=cs.CourseCategory, x=cs.enrolments, orientation="h", marker_color="#6366F1",
                               hovertemplate="%{y}: %{x:,} enrolments<extra></extra>"))
        fig.update_layout(title=title("Enrolments by category (fairly even)"))
        render(fig, 320)

# ===================================================== LEARNER PROFILE
with tabs[1]:
    col = SEG_COLOR[me.segment]
    st.markdown(
        f'<div class="profile" style="background:linear-gradient(110deg,{col},#1E1B4B);">'
        f'<div style="font-size:.85rem;opacity:.85">Learner profile</div>'
        f'<div style="font-size:1.6rem;font-weight:800">{uid} &nbsp;{SEG_ICON[me.segment]} {me.segment}</div>'
        f'<div style="opacity:.92">{int(me.Age)} years old · {me.Gender} · first enrolment {me.first_enrolment:%d %b %Y} · '
        f'latest {me.last_enrolment:%d %b %Y}</div></div>', unsafe_allow_html=True)
    seg_rows = L[L.segment == me.segment]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Courses enrolled", f"{int(me.total_courses)}", f"segment avg {seg_rows.total_courses.mean():.1f}", delta_color="off")
    m2.metric("Categories explored (diversity)", f"{int(me.categories_explored)}", f"{me.avg_courses_per_category:.2f} courses/category", delta_color="off")
    m3.metric("Enrolments per active month", f"{me.enrollment_frequency:.2f}", f"{int(me.active_months)} active months", delta_color="off")
    m4.metric("Total spend", f"{me.total_spend:,.0f}", f"{me.avg_spend_per_course:,.0f} per course", delta_color="off")
    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Preferred category", me.preferred_category)
    m6.metric("Preferred level", me.preferred_level)
    m7.metric("Avg rating of courses taken", f"{me.avg_rating_enrolled:.2f} ★", f"{me.paid_share * 100:.0f}% paid", delta_color="off")
    m8.metric("Learning depth index", f"{me.depth_index:+.2f}",
              f"{int(me.beginner)} beginner / {int(me.advanced)} advanced", delta_color="off",
              help="(advanced - beginner courses) / total courses. +1 = advanced only, -1 = beginner only.")

    pcols = list(D["pct_cols"])
    dev = {c: me["pct_" + c] - seg_rows["pct_" + c].mean() for c in pcols}
    top_c = max(dev, key=lambda c: abs(dev[c]))
    insight(f"{uid} is a <b>{me.segment[:-1] if me.segment.endswith('s') else me.segment}</b> with <b>{int(me.total_courses)}</b> course(s) in <b>{int(me.categories_explored)}</b> "
            f"categor{'y' if me.categories_explored == 1 else 'ies'}. Compared with their segment, the biggest difference is "
            f"<b>{D['pct_cols'][top_c].lower()}</b>, which is {'higher' if dev[top_c] > 0 else 'lower'} than the segment average "
            f"({me['pct_' + top_c]:.0f}th vs {seg_rows['pct_' + top_c].mean():.0f}th percentile).")
    r1, r2 = st.columns([1, 1.1])
    with r1:
        theta = [D["pct_cols"][c] for c in pcols]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=[seg_rows["pct_" + c].mean() for c in pcols] + [seg_rows["pct_" + pcols[0]].mean()],
                                      theta=theta + [theta[0]], name=f"{me.segment} average", line=dict(color=MUTED, dash="dash"),
                                      fill="toself", fillcolor="rgba(148,163,184,0.15)"))
        fig.add_trace(go.Scatterpolar(r=[me["pct_" + c] for c in pcols] + [me["pct_" + pcols[0]]], theta=theta + [theta[0]],
                                      name=uid, line=dict(color=col, width=3), fill="toself", fillcolor="rgba(79,70,229,0.18)"))
        fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100], ticksuffix="")),
                          title=title("Percentile profile vs segment average (0-100)"), legend=dict(orientation="h", y=-0.12))
        render(fig, 420)
    with r2:
        hist = (T[T.UserID == uid].merge(C, on="CourseID").sort_values("TransactionDate"))
        fig = go.Figure()
        for lv in LEVELS:
            h = hist[hist.CourseLevel == lv]
            fig.add_trace(go.Scatter(x=h.TransactionDate, y=h.CourseCategory, mode="markers", name=lv,
                                     marker=dict(size=14, color=LVL_COLOR[lv], line=dict(width=1, color="white")),
                                     text=h.CourseName, hovertemplate="%{text}<br>%{x|%d %b %Y}<extra></extra>"))
        fig.update_layout(title=title("Learning timeline (colour = course level)"), legend=dict(orientation="h", y=-0.12))
        render(fig, 420)
    st.markdown("**Enrolment history**")
    hv = hist[["TransactionDate", "CourseName", "CourseCategory", "CourseLevel", "CourseType", "Amount", "CourseRating"]].copy()
    hv["TransactionDate"] = hv.TransactionDate.dt.strftime("%d %b %Y")
    hv.columns = ["Date", "Course", "Category", "Level", "Type", "Paid", "Rating"]
    st.dataframe(hv, hide_index=True)
    csv_button(hv, "⬇️ Download this learner's history (CSV)", f"{uid}_history.csv", "dl_hist")

# ============================================================ SEGMENTS
with tabs[2]:
    chosen = st.multiselect("Segments to show", SEGMENTS, default=SEGMENTS)
    if not chosen:
        st.info("Select at least one segment.")
    else:
        sv = P.loc[chosen]
        cards = st.columns(len(chosen))
        strat = {
            "Power Learners": "Keep them progressing: advanced tracks, certificates and bundles. They are the revenue core, so protect their experience.",
            "Premium Starters": "Convert the first purchase into a habit: follow up with highly rated courses in the same or an adjacent category, ideally within weeks.",
            "Free-Tier Browsers": "Build the habit first: surface top-rated free courses, then offer a low-friction first paid course. Focus on a second enrolment.",
        }
        for cc, s in zip(cards, chosen):
            r = P.loc[s]
            cc.markdown(
                f'<div class="seg-card" style="border-top:6px solid {SEG_COLOR[s]}"><div style="font-size:1.15rem;font-weight:800;color:{SEG_COLOR[s]}">'
                f'{SEG_ICON[s]} {s}</div><div style="margin:6px 0"><b>{r.learners:,.0f}</b> learners ({r.share_of_learners_pct:.0f}%)</div>'
                f'<div style="font-size:.88rem;color:#334155">{r.total_courses:.1f} courses · {r.categories_explored:.1f} categories<br>'
                f'{r.paid_share * 100:.0f}% paid · {r.total_spend:,.0f} spend per learner<br>'
                f'{r.share_of_enrolments_pct:.0f}% of enrolments · {r.share_of_revenue_pct:.0f}% of revenue<br>'
                f'{r.single_course_learners_pct:.0f}% have a single course</div>'
                f'<div style="margin-top:8px;font-size:.84rem;color:#475569"><b>Suggested strategy (to test):</b> {strat[s]}</div></div>',
                unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([1.2, 1])
        with a:
            fig = go.Figure()
            for s in chosen:
                d = L[L.segment == s]
                fig.add_trace(go.Scattergl(x=d.pc1, y=d.pc2, mode="markers", name=s, marker=dict(size=6, color=SEG_COLOR[s], opacity=0.55),
                                           text=d.UserID, hovertemplate="%{text}<br>" + s + "<extra></extra>"))
            if me.segment in chosen:
                fig.add_trace(go.Scatter(x=[me.pc1], y=[me.pc2], mode="markers", name=f"{uid} (selected)",
                                         marker=dict(symbol="star", size=20, color="#111827", line=dict(width=2, color="white"))))
            ev = D["val"]["pca_explained_variance"]
            fig.update_layout(title=title("Learner map (PCA of the 8 clustering features)"),
                              xaxis_title=f"PC1 ({ev[0] * 100:.0f}% of variance)", yaxis_title=f"PC2 ({ev[1] * 100:.0f}%)",
                              legend=dict(orientation="h", y=-0.15))
            render(fig, 460)
        with b:
            feats = ["total_courses", "categories_explored", "enrollment_frequency", "avg_spend_per_course", "paid_share", "rating_shrunk", "depth_index_shrunk"]
            theta = [D["pct_cols"][c] for c in feats]
            fig = go.Figure()
            for s in chosen:
                d = L[L.segment == s]
                r = [d["pct_" + c].mean() for c in feats]
                fig.add_trace(go.Scatterpolar(r=r + [r[0]], theta=theta + [theta[0]], name=s, line=dict(color=SEG_COLOR[s], width=3)))
            fig.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), title=title("Segment comparison (average percentile)"),
                              legend=dict(orientation="h", y=-0.12))
            render(fig, 460)
        insight(f"The segments are separated mainly by <b>how much</b> learners enrol (Power Learners: {P.loc['Power Learners', 'total_courses']:.0f} courses) "
                f"and <b>whether they pay</b> (Premium Starters {P.loc['Premium Starters', 'paid_share'] * 100:.0f}% paid vs Free-Tier Browsers "
                f"{P.loc['Free-Tier Browsers', 'paid_share'] * 100:.0f}%). Average age is {P.Age.min():.1f} to {P.Age.max():.1f} in every segment, and gender does not differ either.")
        c1, c2 = st.columns(2)
        with c1:
            cm = D["catmix"].loc[chosen]
            fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, text=np.round(cm.values, 0).astype(int).astype(str),
                                       texttemplate="%{text}%", colorscale="Purples", colorbar=dict(title="% of enrolments")))
            fig.update_layout(title=title("Category mix by segment (% of the segment's enrolments)"))
            fig.update_xaxes(tickangle=-35)
            render(fig, 330)
        with c2:
            ps = D["paid_struct"]
            fig = go.Figure()
            for s in chosen:
                fig.add_trace(go.Scatter(x=ps.paid_courses_in_category, y=ps[s], mode="markers", name=s,
                                         marker=dict(size=11, color=SEG_COLOR[s]), text=ps.CourseCategory,
                                         hovertemplate="%{text}<br>%{y:.1f}% of enrolments<extra></extra>"))
            fig.update_layout(title=title("Category share vs number of PAID courses in the category"),
                              xaxis_title="Paid courses in the category (of 5)", yaxis_title="% of segment's enrolments",
                              legend=dict(orientation="h", y=-0.2))
            render(fig, 330)
        pl = D["price_link"]
        note(f"<b>Price structure, not taste:</b> the category mix differs between segments because of which categories offer paid courses. "
             f"Across categories, the share of Premium Starters' enrolments correlates r = {pl['Premium Starters']:.2f} with the number of paid courses "
             f"(Free-Tier Browsers: r = {pl['Free-Tier Browsers']:.2f}). Course <i>levels</i> do not differ between segments.")
        tbl = P.loc[chosen, ["learners", "total_courses", "categories_explored", "enrollment_frequency", "total_spend", "avg_spend_per_course",
                             "paid_share", "avg_rating_enrolled", "share_of_revenue_pct"]].round(2).reset_index()
        tbl.columns = ["Segment", "Learners", "Courses", "Categories", "Enrolments / active month", "Total spend", "Spend / course",
                       "Paid share", "Avg rating", "Revenue share %"]
        st.dataframe(tbl, hide_index=True)
        csv_button(L[["UserID", "segment", "Age", "Gender", "total_courses", "categories_explored", "total_spend", "paid_share", "preferred_category",
                      "preferred_level"]], "⬇️ Download learner segments (CSV, no personal data)", "learner_segments.csv", "dl_seg")

# ======================================================= RECOMMENDATIONS
with tabs[3]:
    st.markdown(f"#### Recommendations for **{uid}** · {SEG_ICON[me.segment]} {me.segment}")
    f1, f2, f3, f4 = st.columns([1.1, 1.3, 0.9, 1])
    lv_sel = f1.multiselect("Level (empty = all)", LEVELS)
    cat_sel = f2.multiselect("Category (empty = all)", sorted(C.CourseCategory.unique()))
    type_sel = f3.multiselect("Price (empty = all)", ["Free", "Paid"])
    min_r = f4.slider("Minimum course rating", 1.0, 5.0, 1.0, step=0.5)
    g1, g2 = st.columns([1.2, 1])
    n_rec = g1.slider("Number of recommendations", 3, 15, 6)
    preset = g2.selectbox("Recommendation style", list(PRESETS) + ["Custom weights"])
    if preset == "Custom weights":
        w1, w2, w3, w4 = st.columns(4)
        weights = {"content": w1.slider("Your interests", 0, 100, 30), "similar": w2.slider("Similar learners", 0, 100, 20),
                   "cluster_pop": w3.slider("Segment popularity", 0, 100, 20), "rating": w4.slider("Course rating", 0, 100, 30)}
        if sum(weights.values()) == 0:
            weights = dict(DEFAULT_WEIGHTS)
    else:
        weights = PRESETS[preset]
        ev = D["ev"]
        row = ev[(ev.protocol == "temporal") & (ev.N == 5) & (ev.method == PRESET_TO_EVAL[preset])]
        rnd = ev[(ev.protocol == "temporal") & (ev.N == 5) & (ev.method == "Random (expected)")]
        if len(row) and len(rnd):
            st.caption(f"Offline test of this style (850 learners, later enrolments): precision@5 = {row.precision.iloc[0] * 100:.1f}% "
                       f"(random {rnd.precision.iloc[0] * 100:.1f}%), average rating of the top 5 = {row.avg_rating_top_n.iloc[0]:.2f}★ "
                       f"(random {rnd.avg_rating_top_n.iloc[0]:.2f}★).")
    recs = REC.recommend(uid, weights, n=n_rec, levels=lv_sel or None, categories=cat_sel or None, types=type_sel or None,
                         min_rating=min_r if min_r > 1.0 else None)
    if recs.empty:
        st.warning("No courses match these filters. Relax the level, category, price or rating filters.")
    else:
        smax = max(float(recs.score.max()), 1e-9)
        left, right = st.columns([1.35, 1])
        with left:
            for r in recs.itertuples():
                price = "Free" if r.CourseType == "Free" else f"{r.CoursePrice:,.0f}"
                st.markdown(
                    f'<div class="rec" style="border-left-color:{LVL_COLOR[r.CourseLevel]}"><div class="rec-rank">#{r.rank}</div>'
                    f'<div style="margin-left:52px"><div class="rec-title">{html.escape(r.CourseName)}</div>'
                    f'<div style="margin:4px 0">{badge(r.CourseLevel, LVL_COLOR[r.CourseLevel])}{badge(r.CourseCategory, "#64748B")}'
                    f'{badge(r.CourseType + (" · " + price if r.CourseType == "Paid" else ""), "#F59E0B" if r.CourseType == "Paid" else "#14B8A6")}</div>'
                    f'<div class="rec-meta">{stars(r.CourseRating)} {r.CourseRating:.1f}/5 · {r.CourseDuration:.0f} h</div>'
                    f'<div class="rec-why"><b>Why:</b> {html.escape(r.reason)}</div>'
                    f'<div class="bar-bg"><div class="bar-fg" style="width:{r.score / smax * 100:.0f}%"></div></div></div></div>',
                    unsafe_allow_html=True)
        with right:
            fig = go.Figure()
            rr = recs.iloc[::-1]
            for k in COMPONENTS:
                fig.add_trace(go.Bar(y=[f"#{a} {n[:24]}" for a, n in zip(rr["rank"], rr.CourseName)], x=rr[k + "_part"], orientation="h",
                                     name=COMP_LABEL[k], marker_color=COMP_COLOR[k]))
            fig.update_layout(barmode="stack", title=title("Why these courses? Score breakdown"), legend=dict(orientation="h", y=-0.18),
                              xaxis_title="Weighted score")
            render(fig, max(380, 60 * len(recs)))
        st.markdown("#### 🛣️ Suggested learning path")
        path, best_cat = REC.learning_path(uid, weights, levels=lv_sel or None, categories=cat_sel or None, types=type_sel or None,
                                           min_rating=min_r if min_r > 1.0 else None)
        if path is None or path.empty:
            st.info("No path available with the current filters (a path only uses courses rated 3.0 or higher).")
        else:
            st.caption(f"Best-fitting category for this learner: **{best_cat}**. Beginner to advanced, skipping courses rated below 3.0.")
            cols = st.columns(len(path))
            for cc, r in zip(cols, path.itertuples()):
                cc.markdown(
                    f'<div class="step" style="border-top:5px solid {LVL_COLOR[r.CourseLevel]}"><div style="color:#64748B;font-size:.8rem">STEP {r.step}</div>'
                    f'<div style="font-weight:700;color:#1E1B4B">{html.escape(r.CourseName)}</div>'
                    f'<div style="margin:4px 0">{badge(r.CourseLevel, LVL_COLOR[r.CourseLevel])}{badge(r.CourseType, "#F59E0B" if r.CourseType == "Paid" else "#14B8A6")}</div>'
                    f'<div style="font-size:.85rem;color:#475569">{stars(r.CourseRating)} {r.CourseRating:.1f} · {r.CourseDuration:.0f} h</div></div>',
                    unsafe_allow_html=True)
        out = recs[["rank", "CourseID", "CourseName", "CourseCategory", "CourseLevel", "CourseType", "CoursePrice", "CourseDuration",
                    "CourseRating", "score", "reason"]]
        csv_button(out, "⬇️ Download these recommendations (CSV)", f"{uid}_recommendations.csv", "dl_recs")
    warn("<b>Read this before relying on the ranking:</b> in the offline test, no recommendation method predicted a learner's later "
         "enrolments significantly better than random, because course popularity and learner preferences are very uniform in this data. "
         "What the engine reliably adds is <b>quality</b> (higher-rated courses) and <b>relevance filters</b> (never repeats a course, respects level, "
         "category and price). See the Model Quality tab.")

# =========================================================== MODEL QUALITY
with tabs[4]:
    val, sel, lift = D["val"], D["sel"], D["lift"]
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Silhouette (K-Means, k=3)", f"{val['silhouette_kmeans']:.2f}", "weak-to-fair structure", delta_color="off",
              help="1 = perfectly separated clusters, 0 = overlapping. 0.26-0.50 is usually read as weak structure.")
    q2.metric("Agreement with hierarchical (ARI)", f"{val['ari_kmeans_vs_ward']:.2f}", f"Ward silhouette {val['silhouette_ward']:.2f}", delta_color="off")
    q3.metric("Stability under resampling (ARI)", f"{val['stability_ari']:.3f}", "80% subsamples, 20 runs", delta_color="off")
    q4.metric("Rating of top-5 vs random", f"{lift['avg_rating_top5_hybrid']:.2f} vs {lift['avg_rating_top5_random']:.2f}",
              f"+{lift['rating_lift_vs_random_stars']:.2f} stars", delta_color="normal")
    insight(f"Three segments is the best compromise: silhouette is highest at k=2 but that only separates heavy from light learners, "
            f"while <b>Calinski-Harabasz peaks at k=3</b>, the elbow bends at k=3, and the k=3 solution is almost perfectly stable ({val['stability_ari']:.3f}). "
            f"k=3 also splits the large casual group by willingness to pay, which is commercially useful.")
    a, b = st.columns(2)
    with a:
        fig = go.Figure(go.Scatter(x=sel.k, y=sel.inertia, mode="lines+markers", line=dict(color=INDIGO, width=3),
                                   marker=dict(size=[16 if k == 3 else 8 for k in sel.k], color=[ "#F59E0B" if k == 3 else INDIGO for k in sel.k])))
        fig.update_layout(title=title("Elbow method (lower inertia is better; k=3 highlighted)"), xaxis_title="k", yaxis_title="Within-cluster sum of squares")
        render(fig, 320)
    with b:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sel.k, y=sel.silhouette, mode="lines+markers", name="K-Means", line=dict(color=INDIGO, width=3)))
        fig.add_trace(go.Scatter(x=sel.k, y=sel.ward_silhouette, mode="lines+markers", name="Hierarchical (Ward)", line=dict(color="#14B8A6", width=3, dash="dot")))
        fig.update_layout(title=title("Silhouette score by k"), xaxis_title="k", yaxis_title="Silhouette", legend=dict(orientation="h", y=-0.2))
        render(fig, 320)
    st.markdown("**Cluster-selection metrics**")
    st.dataframe(sel[["k", "silhouette", "ward_silhouette", "calinski_harabasz", "davies_bouldin", "stability_ari", "ari_kmeans_vs_ward", "min_cluster_pct"]]
                 .round(3).rename(columns={"silhouette": "Silhouette", "ward_silhouette": "Ward silhouette", "calinski_harabasz": "Calinski-Harabasz",
                                           "davies_bouldin": "Davies-Bouldin (lower=better)", "stability_ari": "Stability (ARI)",
                                           "ari_kmeans_vs_ward": "ARI vs Ward", "min_cluster_pct": "Smallest cluster %"}), hide_index=True)
    st.markdown("**Intra-cluster similarity (behavioural consistency)**")
    srows = [{"Segment": s, "Silhouette": v["silhouette"], "Intra-cluster similarity": v["intra_cluster_similarity"],
              "Similarity to other segments": v["inter_cluster_similarity"], "Similarity to own centroid": v["similarity_to_own_centroid"]}
             for s, v in val["segments"].items()]
    st.dataframe(pd.DataFrame(srows).round(2), hide_index=True)
    st.caption("Similarity = cosine similarity of standardised feature vectors. Members are far more similar to each other than to other segments.")

    st.markdown("### Recommender: honest offline test")
    ev = D["ev"][(D["ev"].protocol == "temporal") & (D["ev"].N == 5)].copy()
    rnd = ev[ev.method == "Random (expected)"].iloc[0]
    fig = go.Figure(go.Bar(y=ev.method, x=ev.precision * 100, orientation="h", marker_color=[MUTED if m.startswith("Random") else INDIGO for m in ev.method],
                           error_x=dict(type="data", symmetric=False, array=(ev.precision_hi - ev.precision) * 100,
                                        arrayminus=(ev.precision - ev.precision_lo) * 100, color="#475569"),
                           hovertemplate="%{y}: %{x:.2f}%<extra></extra>"))
    fig.add_vline(x=rnd.precision * 100, line_dash="dash", line_color="#EF4444", annotation_text="random")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(title=title("Precision@5 on later enrolments (95% intervals) - every method overlaps random"), xaxis_title="Precision@5 (%)")
    render(fig, 420)
    t1, t2 = st.columns([1.1, 1])
    with t1:
        fig = go.Figure()
        for r in ev.itertuples():
            fig.add_trace(go.Scatter(x=[r.avg_rating_top_n], y=[r.precision * 100], mode="markers+text", text=[r.method.replace("Hybrid: ", "").replace(" mix", "")],
                                     textposition="top center", showlegend=False,
                                     marker=dict(size=13, color=MUTED if r.method.startswith("Random") else ("#F59E0B" if r.method == "Hybrid (default weights)" else INDIGO))))
        fig.update_layout(title=title("Trade-off: quality of recommended courses vs precision"), xaxis_title="Average rating of the top-5 (stars)",
                          yaxis_title="Precision@5 (%)")
        render(fig, 360)
    with t2:
        et = ev[["method", "precision", "recall", "lift_vs_random_pct", "avg_rating_top_n", "catalogue_coverage_pct", "significantly_better_than_random"]].copy()
        et["precision"] *= 100
        et["recall"] *= 100
        et.columns = ["Method", "Precision@5 %", "Recall@5 %", "Lift vs random %", "Avg rating", "Coverage %", "Beats random?"]
        st.dataframe(et.round(2), hide_index=True)
    note("<b>Protocol:</b> everything (clusters, popularity, similarity) is learned only from enrolments before 1 October 2025, then each learner's later "
         "enrolments are the 'right answers'. A 'leave-last-out' check gives the same conclusion. With 850 learners, differences smaller than about "
         "1 percentage point cannot be told apart from chance.")
    st.markdown("### Engagement lift (proxy)")
    st.markdown(f"There is no completion or satisfaction data, so lift is shown as proxies, clearly **not** measured outcomes:")
    p1, p2 = st.columns(2)
    with p1:
        st.metric("Quality lift (proxy)", f"+{lift['rating_lift_vs_random_pct']:.0f}%", f"{lift['avg_rating_top5_hybrid']:.2f}★ vs {lift['avg_rating_top5_random']:.2f}★ random",
                  delta_color="normal", help="Average rating of the recommended top-5 versus a random unseen course.")
        st.caption(f"Precision lift vs popularity baseline: {lift['precision_lift_vs_popularity_pct']:+.1f}% (not significant).")
    with p2:
        conv = st.slider("What if this % of one-course learners took a second course?", 1, 30, 10)
        extra = lift["single_course_learners"] * conv / 100
        st.metric("Scenario: extra enrolments", f"+{extra:,.0f}", f"+{extra / D['plat']['enrolments'] * 100:.1f}% on today's {D['plat']['enrolments']:,}", delta_color="off")
        st.caption("Illustrative arithmetic only, not a forecast.")

# ============================================================== METHOD
with tabs[5]:
    st.markdown("""
### Learner features (one row per learner)
| Group | Features |
|---|---|
| Engagement | Total courses enrolled, average courses per category, enrolment frequency (enrolments per active month) |
| Preference | Preferred category, preferred level, average rating of courses enrolled |
| Behaviour | Average spend per course, paid share, diversity score (categories explored), learning depth index (advanced minus beginner courses, divided by total) |
| Profile only | Age, gender (do not differ between segments, so they are not used to form segments) |

### Method
1. **Aggregate** transactions to learner level and join demographics.
2. **Pre-process:** z-score the numeric features, log-transform course counts, encode gender, and **shrink** rating and depth towards the catalogue average for learners with few enrolments, so one course cannot define a "preference".
3. **Segment** with K-Means; choose k with elbow, silhouette, Calinski-Harabasz, Davies-Bouldin and resampling stability; validate with Ward hierarchical clustering.
4. **Recommend** with a cluster-aware hybrid: content-based interests + similar learners in the same segment + segment popularity + rating-weighted relevance. Courses already taken are never recommended. The weights are adjustable.
5. **Evaluate** with strict time-based validation against random and popularity baselines, with bootstrap confidence intervals.

### Important notes
* **The data has little preference signal.** Beyond how much learners enrol and whether they pay, behaviour looks near-random (uniform popularity, no age or gender effects). That is why segments are driven by activity and spend, and why no recommender beats random on hit rate.
* **Course labels:** a few course titles conflict with their level (for example "Advanced Python" is labelled Beginner). The supplied `CourseLevel` is used as it is.
* **Privacy:** names and e-mail addresses in the source file are not used or published. 14% of learners are under 18; any live use needs consent and child-safety review.
* **No completion data,** so engagement lift can only be a proxy.
""")
    q = D["quality"]
    st.markdown("### Data quality checks")
    st.dataframe(pd.DataFrame({"Check": ["Learners / courses / enrolments", "Missing values", "Duplicate transaction IDs", "Duplicate learner-course pairs",
                                         "Orphan learner or course IDs", "Amount differs from course price", "Learners under 18",
                                         "Titles conflicting with level", "Duplicate course titles"],
                               "Result": [f"{q['learners']:,} / {q['courses']} / {q['enrolments']:,}", q["missing_values"], q["duplicate_transaction_ids"],
                                          q["duplicate_learner_course_pairs"], q["orphan_learner_ids"] + q["orphan_course_ids"],
                                          q["amount_differs_from_course_price"], q["learners_under_18"],
                                          ", ".join(q["course_titles_conflicting_with_level"]), ", ".join(q["duplicate_course_titles"])]}).astype(str),
                 hide_index=True)
    csv_button(L, "⬇️ Download all learner profiles with segments (CSV)", "learner_profiles.csv", "dl_prof")

st.markdown('<div class="footer">EduPro learner segmentation &amp; recommendation | Unified Mentor Data Analytics Internship project</div>', unsafe_allow_html=True)
