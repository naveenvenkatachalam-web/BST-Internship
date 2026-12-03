# British Airways Passenger Reviews: Data Cleaning & Visualization

# Thiranex Data Science Internship: Task 1 & Task 2

**Intern:** Naveen
**Domain:** Data Science
**Dataset used in both tasks:** British Airways Passenger Reviews (2016 - 2023, Kaggle)

---

## Repository Structure
```
Thiranex-Internship/
├── README.md
├── Task1_Data_Cleaning.ipynb        # Cleaning and visualization (code, outputs, charts)
├── Task1_Data_Cleaning.csv          # Cleaned dataset
└── Task2_Predictive_Modeling.ipynb  # Machine learning models and evaluation
```

## Tools
Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | SciPy | Google Colab

---

# Task 1: Data Cleaning & Visualization

## Objective
Take a raw dataset, clean it (missing values, duplicates, outliers, formatting issues) and turn it into visual insights.

## Dataset
| Item | Details |
|---|---|
| Name | British Airways Passenger Reviews (2016 - 2023) |
| Source | Kaggle |
| Raw size | 2,500 rows x 8 columns |
| Columns | `reviews`, `date`, `country`, `seat_type`, `recommended`, `stars`, `route`, `type_of_traveller` |

## Data Cleaning Process
| Step | Issue found | Action taken |
|---|---|---|
| 1 | Missing values | None found in any column |
| 2 | Extra whitespace in text columns | Stripped leading and trailing spaces |
| 3 | `date` stored as text (e.g. "1st August 2023") | Removed the st/nd/rd/th suffix, then converted to datetime. Final invalid dates: 0 |
| 4 | Review text began with a "Trip Verified \|" label | Removed the prefix |
| 5 | Duplicate reviews | 2 found and removed (2,500 to 2,498 rows) |
| 6 | Outliers in review length | [__] outliers found with the IQR method and capped at the limits (not deleted) |
| 7 | Feature engineering | Added `year` and `review_length` (word count) |

## Visualizations
1. Distribution of star ratings
2. Average rating by seat type
3. Number of reviews per year
4. Recommendation (yes/no) by seat type
5. Review length by seat type (box plot)
6. Heatmap of average rating: seat type vs traveller type

## Key Findings
- **3 stars** is the most common rating, followed by 5 stars.
- **Average ratings are similar across all cabins** (about 4.1 to 4.3).
- Every cabin has **more "no" than "yes"** recommendations.
- Review volume **peaked in 2016-2017** and dropped sharply in **2020-2021**, matching the global travel slowdown.
- Review length has **many high outliers** in every cabin.

## Data Quality Observations
- `stars` and `recommended` are weakly aligned, as many 1-star reviews are marked "yes".
- `route`, `country` and `type_of_traveller` often do not match the review text, so the analysis relies mainly on `stars`, `recommended`, `seat_type`, `date` and `review_length`.

---

# Task 2: Predictive Modeling Using Machine Learning

## Objective
Build and evaluate supervised learning models that predict whether a passenger **recommends** British Airways (yes/no).

## Approach
| Item | Details |
|---|---|
| Data | Cleaned dataset from Task 1 (2,498 reviews) |
| Target | `recommended` (yes = 1, no = 0). Class split: 64.9% no, 35.1% yes |
| Split | 80% train / 20% test (500 test reviews), stratified, `random_state=42` |
| Features | TF-IDF of review text (top 2,000 words), seat type, traveller type, stars, review length |
| Models | Logistic Regression, Decision Tree (max depth 6), Random Forest (200 trees) |
| Evaluation | Accuracy, ROC-AUC, confusion matrix, ROC curves, classification report |

The text vectorizer was fitted on the training data only, so the test set stayed unseen.

## Results
| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** | **0.878** | **0.946** |
| Random Forest | 0.868 | 0.928 |
| Decision Tree | 0.786 | 0.788 |
| *Baseline (always predict "no")* | *0.648* | *-* |

### Best model: Logistic Regression
| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| no | 0.87 | 0.95 | 0.91 | 324 |
| yes | 0.89 | 0.74 | 0.81 | 176 |

## Conclusions
- All three models beat the 64.8% baseline.
- Logistic Regression performed best, with an AUC of 0.946, which means it separates "yes" and "no" reviews very well.
- The Decision Tree was the weakest. A single shallow tree cannot use the 2,000 text features well, and Random Forest improves on it by combining many trees.
- The model detects "no" reviews better (recall 0.95) than "yes" reviews (recall 0.74), so it misses about 1 in 4 positive reviews.
- The review text is likely the strongest signal, since reviewers often state in their own words whether they would recommend the airline. This was not tested separately.

## Limitations
- Small dataset (2,498 reviews, 500 in the test set).
- "Yes" is the minority class (35%).
- Possible next steps: class weighting, cross-validation, hyperparameter tuning and other text features.

---

## How to Run
1. Open the notebook in Google Colab.
2. Task 1: upload the original Kaggle file (`British_Airway_Review.csv`) and run all cells in order.
3. Task 2: upload `Task1_Data_Cleaning.csv` and run all cells in order.

## Author
**Naveen**
Data Science Intern, Thiranex
Data Science Intern, Thiranex
