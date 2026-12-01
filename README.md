# Student Segmentation & Personalised Course Recommendation System for EduPro

Segments 3,000 EduPro learners into behavioural groups and recommends courses with a cluster-aware hybrid
recommender, delivered as an interactive Streamlit dashboard. Includes a research paper and an executive summary.

**Live dashboard:** _paste your Streamlit link here_  
**Research paper:** _paste your Google Drive link here_

## Headline results
* **Three learner segments** (K-Means, k = 3; validated with Ward hierarchical clustering, ARI 0.75; stability under resampling 0.995):
  * **Power Learners** - 15.6% of learners, 61% of enrolments, 62% of revenue (about 13 courses each).
  * **Premium Starters** - 29.3% of learners; casual learners who pay for their course(s) (88% paid).
  * **Free-Tier Browsers** - 55.1% of learners; casual learners on free courses (7% paid), 6% of revenue.
* **54% of learners enrolled in only one course**: the largest opportunity is a second enrolment.
* Silhouette 0.38 (weak-to-fair structure). Segments differ by activity and spend, not by age, gender or level; their
  category mix reflects which categories have paid courses.
* **Recommender, honest result:** on forward-in-time validation (850 learners) no method beats random on hit rate
  (precision@5 4.5% vs 4.4% random), because learner choices in this data are almost random. The hybrid recommends
  **better-rated courses (4.16 vs 3.09 stars)** with no loss of precision.

## Dashboard
Tabs: Overview, Learner Profile, Segments, Recommendations, Model Quality, Method & Data.
Pick a learner in the sidebar, view their segment and profile, filter recommendations by level, category, price and
rating, change the recommendation weights, see why each course was suggested, and follow a suggested learning path.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this folder to a **public** GitHub repository (so `app.py` is at the top level).
2. Go to https://share.streamlit.io, sign in with GitHub and click **Create app**.
3. Pick the repository, branch `main`, main file `app.py`, then **Deploy**.

## Re-run the analysis
```bash
pip install -r requirements-pipeline.txt
python src/run_pipeline.py      # features, clustering, evaluation; writes outputs/
python src/make_figures.py      # rebuilds outputs/figures/
```
The original Excel file contains learner e-mail addresses, so it is **not** included. The pipeline uses the sanitised
tables in `data/` (`users.csv`, `courses.csv`, `transactions.csv`). If you place the original workbook at
`data/raw/EduPro_Online_Platform.xlsx`, the pipeline will sanitise it again first.

## Method in brief
1. Aggregate enrolments to one profile per learner (engagement, preference and behaviour features, demographics).
2. Standardise, log-transform counts, and shrink rating and depth towards the catalogue average for learners with few enrolments.
3. K-Means with elbow, silhouette, Calinski-Harabasz, Davies-Bouldin and resampling stability; validate with Ward clustering.
4. Recommend with a weighted hybrid: content-based interest (0.30) + similar learners in the segment (0.20) + segment popularity (0.20) + rating (0.30). Never repeats a course. Weights are adjustable.
5. Evaluate forward in time (train before 1 Oct 2025, test after) against random and popularity baselines with bootstrap intervals; leave-last-out as a check.

## Project structure
```
app.py                        Streamlit dashboard
requirements.txt              dashboard dependencies
requirements-pipeline.txt     extra dependencies to re-run the analysis
data/                         sanitised tables (no names or e-mail addresses)
outputs/                      all result tables (CSV/JSON); figures/ holds paper charts
src/config.py                 settings (k, features, weights)
src/features.py               sanitising, validation, learner features
src/segmentation.py           K-Means, hierarchical clustering, model selection, validation
src/recommender.py            hybrid recommender (also used live by the dashboard)
src/evaluation.py             forward-validation and leave-last-out evaluation
src/eda_tests.py              tests for preference structure
src/run_pipeline.py           runs everything
src/make_figures.py           paper figures
report/                       research paper and executive summary (DOCX and PDF)
```

## Limitations
* The data are very uniform: little preference signal beyond activity level and price, so no recommender can beat chance on hit rate.
* One year of data; no completion or satisfaction outcomes, so "engagement lift" is a proxy only.
* Weak-to-fair cluster structure; the two casual segments overlap.
* Some course titles conflict with their level (for example "Advanced Python" is labelled Beginner); the supplied level is used.
* 14% of learners are under 18: consent and child-safety review needed before any live use.
