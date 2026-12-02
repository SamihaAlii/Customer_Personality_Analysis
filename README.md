# Customer Personality Analysis & Customer Segmentation

## Project Overview

This project explores customer purchasing behaviour using unsupervised machine learning techniques. The objective is to identify customer segments based on demographic information, spending patterns, purchasing channels, and campaign-related behaviour.

The project applies data preprocessing, feature engineering, dimensionality reduction, and multiple clustering algorithms to investigate whether meaningful customer groups can be identified.

## Dataset

- **Dataset:** Customer Personality Analysis
- **Observations:** 2,240 customers
- **Original features:** 29
- **Problem type:** Unsupervised Learning — Customer Segmentation

The dataset contains information about:
- Customer demographics
- Income and household composition
- Spending across different product categories
- Web, catalog, and store purchases
- Marketing campaign acceptance
- Customer complaints and responses

## Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Workflow

### 1. Data Exploration and Preprocessing

- Inspected dataset structure, data types, and missing values.
- Handled missing Income values.
- Removed irrelevant and constant columns.
- Created customer age and tenure features.
- Encoded categorical variables.
- Examined numerical feature distributions and skewness.
- Applied logarithmic transformation (`log1p`) to Income and spending features.

### 2. Feature Scaling

Applied StandardScaler to standardise numerical features before clustering.

### 3. Dimensionality Reduction — PCA

Applied Principal Component Analysis to reduce dimensionality while retaining important information.

- Original processed features: 32
- Selected principal components: 17
- Cumulative explained variance: approximately 82.02%

### 4. Clustering Algorithms

Implemented and explored three clustering approaches:

**K-Means**
- Tested cluster counts from K=2 to K=10.
- Evaluated clustering using the Silhouette Score.

**Bisecting K-Means**
- Explored divisive clustering.
- Compared `biggest_inertia` and `largest_cluster` splitting strategies.

**DBSCAN**
- Experimented with different `eps` and `min_samples` values.
- Investigated density-based clustering and noise detection.

### 5. Model Evaluation

Compared clustering performance using Silhouette Scores, cluster counts, and noise percentages.

#### K-Means Results

| Number of clusters | Original data | PCA data |
|---|---:|---:|
| 2 | 0.168 | 0.209 |
| 3 | 0.123 | 0.154 |
| 4 | 0.125 | 0.151 |
| 5 | 0.095 | 0.151 |
| 6 | 0.101 | 0.124 |
| 7 | 0.103 | 0.131 |

The highest recorded K-Means Silhouette Score was **0.209**, achieved using PCA-transformed data with K=2.

Bisecting K-Means also achieved its highest recorded score of 0.209 with PCA and K=2.

DBSCAN experiments highlighted the difficulty of identifying dense clusters in this high-dimensional dataset. Some parameter combinations classified nearly all observations as noise.

### 6. Customer Cluster Profiling

Compared cluster-level feature averages against overall customer averages to investigate differences in:

- Income
- Age and customer tenure
- Product spending
- Purchase behaviour
- Shopping channels

The `Response` feature was excluded from the clustering inputs so it could be used separately for post-clustering analysis.

## Key Findings

- PCA improved the best recorded K-Means Silhouette Score from 0.168 to 0.209.
- K=2 achieved the strongest K-Means result among the tested configurations.
- Bisecting K-Means produced comparable results at K=2.
- DBSCAN was sensitive to parameter selection and produced substantial noise in the tested configurations.
- The relatively low Silhouette Scores suggest overlapping customer groups and limited cluster separation.

These results indicate that further investigation is needed before treating the identified groups as actionable customer segments.

## Limitations and Future Improvements

- Investigate alternative feature selection and dimensionality reduction approaches.
- Further tune DBSCAN using k-distance analysis.
- Explore alternative clustering algorithms.
- Evaluate cluster stability and interpretability.
- Analyse campaign response rates across meaningful customer segments.
- Investigate whether alternative preprocessing strategies improve cluster separation.

## Repository Structure

```text
customer-personality-analysis/
│
├── Customer_Personality_Analysis_Clustering.ipynb
├── marketing_campaign.csv
├── README.md
├── requirements.txt
│
└── images/
    └── cluster-profile-heatmap.png
```

## Conclusion

This project provided practical experience with unsupervised machine learning, including data preprocessing, feature engineering, PCA, K-Means, Bisecting K-Means, DBSCAN, and clustering evaluation.

It also demonstrates the importance of interpreting clustering results beyond evaluation metrics when working with real-world customer data.
