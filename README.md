[Uploading README (1).md…]()
# Ovo-Analysis-# OVO Analysis — Customer Experience & FinTech Intelligence

**Digital Wallet Analytics · Voice of Customer · Exploratory Data Analysis · Text Mining · Unsupervised Machine Learning**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?logo=scikitlearn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Exploratory%20Analysis-7353BA)

## 1. Project Overview

This project explores customer feedback about OVO, an Indonesian digital wallet, using 83,182 review records. It combines descriptive analytics, temporal analysis, Indonesian-language text exploration, statistical testing, and unsupervised machine learning to investigate customer experience and review engagement.

The objective is to translate unstructured customer feedback into actionable hypotheses for product improvement, service reliability, customer support, and stakeholder decision-making. This is an independent portfolio project, not an official OVO report or an evaluation of its current service performance.

**Main notebook:** [Ovo.ipynb](Ovo.ipynb)

## 2. Analytical Objectives

- Examine the distribution of customer ratings and review engagement.
- Identify temporal patterns in ratings and review submission activity.
- Explore relationships between ratings, review length, and thumbs-up counts.
- Compare engagement with low-rated and high-rated reviews using a nonparametric test.
- Identify review-level segments using K-Means clustering.
- Discover recurring expressions in Indonesian-language reviews using word clouds and bigram frequency analysis.
- Translate findings into evidence-informed product and customer experience priorities.

## 3. Dataset Overview

The notebook reads `ovo.csv`. The source CSV, collection method, sampling frame, and license were not supplied with the notebook; the results below are drawn from its saved outputs.

| Indicator | Value |
|---|---:|
| Original review records | 83,182 |
| Original columns | 5 |
| Missing values in original columns | 0 |
| Repeated review texts removed | 469 |
| Review records after text deduplication | 82,713 |
| Columns immediately after cleaning | 4 |
| Rating range | 1–5 stars |
| Observed monthly trend coverage (from chart) | Approximately late 2018–early 2025 |

### Data dictionary

| Variable | Description | Treatment |
|---|---|---|
| `Unnamed: 0` | Original row index | Removed |
| `created_at` | Review timestamp | Converted to datetime |
| `score` | User-submitted star rating | Retained; used as ordinal rating and clustering feature |
| `content` | Review text | Retained; exact-text duplicates removed |
| `thumbsUpCount` | Number of thumbs-up reactions | Retained; proxy for review engagement |

### Engineered features

| Feature | Definition |
|---|---|
| `year_month` | Monthly period derived from the review timestamp |
| `day_of_week` | Ordered weekday category |
| `hour_of_day` | Hour of review submission |
| `review_length` | Number of characters in the review text |
| `word_count` | Number of whitespace-separated words |
| `cluster` | K-Means review segment label |

## 4. Analytical Workflow

```mermaid
flowchart TD
    A[OVO review dataset] --> B[Data quality assessment]
    B --> C[Timestamp conversion and text deduplication]
    C --> D[Feature engineering]
    D --> E[Exploratory and temporal analysis]
    D --> F[Text mining]
    D --> G[Statistical analysis]
    D --> H[K-Means review segmentation]
    E --> I[Customer experience intelligence]
    F --> I
    G --> I
    H --> I
    I --> J[Product and stakeholder decision support]
```

| Method | Implementation |
|---|---|
| Descriptive statistics | Data types, missingness, unique values, summary statistics |
| Univariate analysis | Rating distribution and log-scale thumbs-up histogram |
| Temporal analysis | Monthly average rating, hourly review counts, weekday rating proportions |
| Behavioral analytics | Review character length, word count, and engagement by rating |
| Text mining | Rating-based word clouds and top 10 negative-review bigrams |
| Correlation | Spearman rank correlation |
| Hypothesis testing | Two-sided Mann–Whitney U test |
| Unsupervised learning | StandardScaler and K-Means clustering |

## 5. Key Findings

### 5.1 Rating and engagement distribution

The original dataset has a mean rating of **2.33 out of 5** and a median of **1 star**. The saved cleaned-data rating plot also shows that one-star reviews are the largest rating category. These patterns indicate substantial dissatisfaction among the reviews included in this dataset, but they cannot establish dissatisfaction among all OVO customers.

| Metric (original dataset, n = 83,182) | Rating | Thumbs-up count |
|---|---:|---:|
| Mean | 2.325515 | 2.009786 |
| Standard deviation | 1.700360 | 24.338824 |
| Median | 1 | 0 |
| Minimum | 1 | 0 |
| Maximum | 5 | 2,282 |

Thumbs-up counts are highly right-skewed: most reviews receive little or no engagement, while a small subset attracts substantial attention. The saved bar chart shows the highest mean thumbs-up count for one-star reviews.

### 5.2 Temporal and review-writing patterns

The saved charts indicate that:

- Monthly average ratings fluctuate, with generally lower values in the later part of the observed period than in early 2019.
- Review submission volume peaks around 18:00 in the hourly chart (dataset time zone unspecified).
- One-star reviews account for the largest rating share across all weekdays.
- Lower-rated reviews tend to be longer than five-star reviews, in both character and word count comparisons.

These are descriptive observations, not evidence that a specific product update, outage, or time of day caused dissatisfaction.

### 5.3 Spearman rank correlation

| Variable pair | Spearman rho |
|---|---:|
| Rating vs. thumbs-up count | -0.10 |
| Rating vs. review length | -0.32 |
| Thumbs-up count vs. review length | +0.34 |

Values are rounded to two decimals, as displayed in the notebook heatmap. Lower-rated reviews tend to be longer, and longer reviews tend to receive more thumbs-up reactions. The association between rating and thumbs-up count is comparatively weak. Correlation does not imply causation.

### 5.4 Nonparametric hypothesis testing

The notebook compares thumbs-up counts between low-rated reviews (1–2 stars) and high-rated reviews (4–5 stars). Three-star reviews are excluded from this comparison.

- **H0:** The two groups have the same thumbs-up count distribution.
- **H1:** The groups differ in their thumbs-up count distributions.
- **Test:** Mann–Whitney U, two-sided.
- **U statistic:** 679,462,407.0
- **p-value:** 1.059693659570414 × 10⁻¹⁵⁵

At a significance threshold of 0.05, the notebook rejects H0. The result indicates a statistically detectable difference under the test assumptions; it does not quantify practical importance, establish a causal effect, or prove a difference in means or medians. An effect size, confidence interval, and assessment of dependence between reviews should be included in future work.

## 6. Customer Experience Segmentation — K-Means

The notebook applies `StandardScaler` to three numerical features: `score`, `thumbsUpCount`, and `review_length`. It evaluates within-cluster sum of squares (WCSS) for K = 1–7, then fits a three-cluster model using `random_state=42` and `n_init=10`.

**K = 3 is the notebook's selected exploratory configuration, not a validated optimum.** The saved elbow plot also suggests K = 4 warrants investigation.

| Cluster | Proposed interpretation | Reviews | Share | Mean rating | Mean thumbs-up | Mean review length (characters) |
|---|---|---:|---:|---:|---:|---:|
| 0 | Low-rated, low-engagement reviews | 55,754 | 67.41% | 1.21 | 1.96 | 154.14 |
| 1 | High-engagement, predominantly low-rated profile | 58 | 0.07% | 1.97 | 710.74 | 348.03 |
| 2 | High-rated, low-engagement reviews | 26,901 | 32.52% | 4.60 | 0.58 | 90.43 |
| **Total** | | **82,713** | **100.00%** | | | |

Cluster means and counts are taken from the saved notebook output; shares are calculated from those counts. The labels are interpretive descriptions, not supervised class labels. Each observation is a review, not a verified unique customer.

### Strategic interpretation

Cluster 1 is particularly interesting for customer support and product triage: although it contains only 58 records, its reviews have exceptionally high average engagement. These reviews could be manually examined to identify potentially recurring service issues. High engagement may also reflect review age, visibility, or other unmeasured factors; it is not a validated severity or business-risk score.

## 7. Indonesian-Language Text Mining

### Rating-based review groups

| Group | Rating definition | Analysis |
|---|---|---|
| Negative proxy | 1–2 stars | Word cloud and bigram frequency |
| Positive proxy | 4–5 stars | Word cloud |
| Middle rating | 3 stars | Excluded from positive/negative word clouds and group test |

Ratings are used as sentiment proxies rather than independently validated text sentiment labels. The notebook does not train a sentiment classifier or implement a topic model.

### Top 10 bigrams in low-rated reviews

The following order is taken from the saved `CountVectorizer` chart (two-word phrases, without custom stop-word removal):

| Rank | Indonesian bigram | Approximate English meaning |
|---:|---|---|
| 1 | `top up` | Add funds / top up |
| 2 | `gak bisa` | Cannot / unable to |
| 3 | `tidak bisa` | Cannot / unable to |
| 4 | `ga bisa` | Cannot / unable to |
| 5 | `upgrade ke` | Upgrade to |
| 6 | `bisa di` | Can be / can at (context dependent) |
| 7 | `aplikasi ini` | This application |
| 8 | `saya sudah` | I have already |
| 9 | `tidak ada` | There is no / unavailable |
| 10 | `ovo saya` | My OVO |

The prominence of `top up`, `upgrade ke`, and variants of `tidak bisa` suggests that funding, account upgrades, and difficulties completing actions deserve further contextual investigation. These phrase counts are not confirmed incident counts. Indonesian slang normalization, negation handling, and manual coding would help refine interpretation.

## 8. Business Intelligence & Stakeholder Applications

| Evidence signal | Proposed action | Potential owner |
|---|---|---|
| Top-up-related expressions | Review top-up journeys and reconcile feedback with operational incident data | Payments / Engineering |
| Account upgrade expressions | Investigate verification and upgrade friction | Product / Customer Experience |
| High-engagement review segment | Manually triage prominent reviews and assess recurring issues | Customer Support / CX |
| Monthly rating fluctuations | Compare rating trends with release history and service incidents | Product Analytics |
| Longer low-rated reviews | Use qualitative coding to identify detailed customer pain points | UX Research |
| Positive review expressions | Explore valued experiences to inform service improvements | Product / Marketing |

These are recommended investigations, not interventions implemented by OVO. Their effectiveness would need to be assessed against independently measured business and service outcomes.

## 9. Visualizations

All figures are embedded in [Ovo.ipynb](Ovo.ipynb). The notebook includes 13 plots:

- Rating distribution and log-scale thumbs-up distribution.
- Monthly rating trends.
- Review character-length box plot and mean thumbs-up by rating.
- Hourly review volume and weekday rating proportions.
- Review word-count violin plot.
- Positive and negative word clouds (combined figure).
- K-Means elbow curve and cluster scatter plot.
- Spearman correlation heatmap.
- Top 10 negative-review bigram chart.

## 10. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Analytical programming |
| Jupyter Notebook | Reproducible workflow and visualization |
| pandas / NumPy | Data manipulation and numerical computation |
| Matplotlib / Seaborn | Data visualization |
| SciPy | Nonparametric statistical inference |
| scikit-learn | Feature scaling, clustering, and n-gram vectorization |
| WordCloud | Exploratory text visualization |

## 11. Getting Started

### Repository structure

```text
ovo-customer-experience-analysis/
├── README.md
├── Ovo.ipynb
└── ovo.csv              # Required input; not supplied with the notebook
```

### Installation

From the repository directory, create and activate a Python virtual environment if desired, then install the dependencies:

```bash
python -m pip install pandas numpy matplotlib seaborn scipy scikit-learn wordcloud jupyter
```

Place the authorized `ovo.csv` dataset in the same directory as `Ovo.ipynb`. Open the notebook:

```bash
jupyter notebook Ovo.ipynb
```

Run the cells in order. The notebook includes a WordCloud installation cell; if the dependency is already installed in the active kernel, that cell can be skipped. Some saved outputs contain Seaborn deprecation warnings; future versions may require explicit `hue` assignments in plotting calls.

The notebook can be viewed with its saved outputs without the CSV, but rerunning it requires the dataset. Exact dependency versions have not been locked, and the analysis has not been independently rerun for this README.

## 12. Limitations & Responsible Analytics

- Dataset provenance, exact date boundaries, sampling representativeness, and license remain unverified. Reviews cannot be treated as a representative survey of the full OVO user population.
- Exact-text deduplication can remove legitimate reviews with identical wording. Unique customer identifiers are not present in the analytical schema.
- Review engagement is affected by visibility, age, platform ranking, and other factors not controlled in the notebook.
- Rating-based sentiment proxies can misclassify mixed or sarcastic feedback. No validated sentiment model or Indonesian-specific preprocessing is implemented.
- K-Means is sensitive to outliers, scaling, and cluster geometry; thumbs-up counts are heavily skewed. Cluster stability, silhouette scores, alternative transformations, and alternative values of K remain to be evaluated.
- Statistical significance does not imply a large effect, and the observational analysis does not establish causal relationships.
- Review text may contain personal or sensitive information. Confirm data-use rights and remove identifying information before publishing the raw dataset or notebook outputs. No open-data or software license is asserted here.

## 13. Future Research Directions

- Indonesian NLP: slang normalization, contextual sentiment analysis, and aspect-based classification.
- Human-validated complaint taxonomy covering transaction failures, account verification, fees, and customer support.
- Robust segmentation using log-transformed engagement features and cluster stability evaluation.
- Effect sizes and exposure-adjusted engagement models, where suitable metadata is available.
- Review monitoring dashboards and integration with authorized operational data.
- Evaluation of product interventions using predefined customer experience metrics.

## 14. Portfolio Context

This project demonstrates an interdisciplinary approach to **customer experience intelligence, computational analytics, behavioral insights, and evidence-informed business strategy**. It connects data science with human-centered product development and stakeholder decision support in the Southeast Asian digital economy.

**Science. Strategy. Technology. Human Behavior.**
