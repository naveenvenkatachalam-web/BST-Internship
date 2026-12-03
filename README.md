# British Airways Passenger Reviews: Data Cleaning & Visualization

**Thiranex Data Science Internship | Task 1**

## Overview
This project takes a raw dataset of British Airways passenger reviews, cleans it (missing values, duplicates, outliers, formatting issues) and turns it into visual insights using Python.

## Dataset
| Item | Details |
|---|---|
| Name | British Airways Passenger Reviews (2016 - 2023) |
| Source | Kaggle |
| Raw size | 2,500 rows x 8 columns |
| Columns | `reviews`, `date`, `country`, `seat_type`, `recommended`, `stars`, `route`, `type_of_traveller` |

## Tools
Python | Pandas | Matplotlib | Seaborn | Google Colab

## Data Cleaning Process
| Step | Issue found | Action taken |
|---|---|---|
| 1 | Missing values | None found in any column |
| 2 | Extra whitespace in text columns | Stripped leading and trailing spaces |
| 3 | `date` stored as text (e.g. "1st August 2023") | Removed the st/nd/rd/th suffix, then converted to datetime. Final invalid dates: 0 |
| 4 | Review text started with a "Trip Verified \|" label | Removed the prefix |
| 5 | Duplicate reviews | 2 duplicates found and removed (2,500 to 2,498 rows) |
| 6 | Outliers in review length | [__] outliers detected with the IQR method and capped at the limits (not deleted) |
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
- `route`, `country` and `type_of_traveller` often do not match the review text, so conclusions rely mainly on `stars`, `recommended`, `seat_type`, `date` and `review_length`.

## Repository Structure
```
Thiranex-Internship/
├── README.md
├── Task1_Data_Cleaning.ipynb   # Code, outputs and charts
└── Task1_Data_Cleaning.csv     # Cleaned dataset


## Task 2: Predictive Modeling Using Machine Learning
**Goal:** Predict whether a reviewer recommends British Airways (yes/no).

| Item | Details |
|---|---|
| Data | Cleaned Task 1 dataset (2,498 reviews), 80/20 train-test split |
| Features | TF-IDF of review text, seat type, traveller type, stars, review length |
| Models | Logistic Regression, Decision Tree, Random Forest |
| Evaluation | Accuracy, ROC-AUC, confusion matrix, ROC curves |

| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 0.878 | 0.946 |
| Decision Tree | 0.786 | 0.788 |
| Random Forest | 0.868 | 0.928 |

Baseline (always guess "no"): 0.648. **Best model: Logistic Regression.**

The model detects "no" reviews better (recall 0.95) than "yes" reviews (recall 0.74).
Notebook: `Task2_Predictive_Modeling.ipynb`
```

## How to Run
1. Open `Task1_Data_Cleaning.ipynb` in Google Colab.
2. Upload the original Kaggle file (`British_Airway_Review.csv`).
3. Run all cells in order.

## Author
**Naveen**
Data Science Intern, Thiranex
