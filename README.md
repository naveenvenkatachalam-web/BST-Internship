# Thiranex Data Science Internship: Tasks 1, 2 and 3

**Intern:** Naveen
**Domain:** Data Science (virtual internship)
**Dataset:** British Airways Passenger Reviews (2016 - 2023, Kaggle), used in all three tasks

## About this repository
This repository holds my work for the first three tasks of the Thiranex Data Science internship. All three tasks use one dataset, so the work follows one story:

1. **Task 1:** clean the raw data and visualize it
2. **Task 2:** build models that make predictions from the cleaned data
3. **Task 3:** explore the data in depth to find patterns and the factors behind them

## Repository structure
```
Thiranex-Internship/
├── README.md
├── Task1_Data_Cleaning.ipynb        # Cleaning and visualization (code, outputs, charts)
├── Task1_Data_Cleaning.csv          # Cleaned dataset
├── Task2_Predictive_Modeling.ipynb  # Machine learning models and evaluation
└── Task3_EDA.ipynb                  # Exploratory data analysis report
```

## Tools used
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Google Colab

## About the dataset
| Item | Details |
|---|---|
| Name | British Airways Passenger Reviews (2016 - 2023) |
| Source | Kaggle |
| Raw size | 2,500 reviews x 8 columns |
| Columns | `reviews`, `date`, `country`, `seat_type`, `recommended`, `stars`, `route`, `type_of_traveller` |

Each row is one passenger review: the review text, the date, the seat type (Economy, Business, etc.), a star rating, whether the passenger recommends the airline (yes or no), and the type of traveller.

---

# Task 1: Data Cleaning and Visualization

## Goal
Take a raw dataset, fix its problems (missing values, duplicates, outliers, wrong formats) and show what it says using charts.

## What I did
| Step | Problem found | What I did and why |
|---|---|---|
| 1 | Missing values | Checked every column. None were missing, so nothing needed filling. |
| 2 | Extra spaces in text | Removed spaces at the start and end of text so identical values match. |
| 3 | Dates stored as text (e.g. "1st August 2023") | Removed "st/nd/rd/th", then converted to real dates. My first attempt turned 2,296 dates into empty values, so I corrected it. Final invalid dates: 0. |
| 4 | Review text started with "Trip Verified \|" | Removed the label so only the real review remains. |
| 5 | Duplicate reviews | Found 2 and removed them (2,500 rows became 2,498). |
| 6 | Outliers in review length | Detected unusually long and short reviews with the IQR method. I capped them at the limits instead of deleting them, so no data was lost. |
| 7 | New useful columns | Added `year` and `review_length` (number of words in the review). |

## Charts made
1. How many reviews got each star rating
2. Average rating by seat type
3. Number of reviews per year
4. Recommended yes/no by seat type
5. Review length by seat type (box plot, shows outliers)
6. Heatmap of average rating: seat type vs traveller type

## What I found
- **3 stars** is the most common rating, followed by 5 stars.
- **Average ratings are similar in every cabin** (about 4.1 to 4.3).
- **Every cabin has more "no" than "yes"** recommendations.
- The number of reviews **peaked in 2016-2017** and **dropped sharply in 2020-2021**, which matches the global travel slowdown.
- **Review length has many high outliers** in every cabin.

## Data quality problems noticed
- `stars` and `recommended` do not match well. Many 1-star reviews are marked "yes".
- `route`, `country` and `type_of_traveller` often do not match what the review text says.

Because of this, I trust the columns that come from the review itself (`stars`, `recommended`, `seat_type`, `date`, `review_length`) more than the others.

---

# Task 2: Predictive Modeling Using Machine Learning

## Goal
Build models that predict whether a passenger **recommends** British Airways (yes or no), and test how good they are.

## How I did it
| Item | Details |
|---|---|
| Data | The cleaned data from Task 1 (2,498 reviews) |
| What to predict | `recommended` (yes = 1, no = 0). About 65% of reviews are "no" and 35% are "yes". |
| Train/test split | 80% to train the models, 20% (500 reviews) to test them on reviews they have never seen |
| Inputs given to the models | The review text (turned into numbers with TF-IDF, top 2,000 words), seat type, traveller type, stars and review length |
| Models compared | Logistic Regression, Decision Tree, Random Forest |
| How I measured them | Accuracy, ROC-AUC, confusion matrix, ROC curves, classification report |

The text converter was fitted on the training data only, so the test data stayed unseen. This keeps the results honest.

## Results
| Model | Accuracy | ROC-AUC |
|---|---|---|
| **Logistic Regression** | **0.878** | **0.946** |
| Random Forest | 0.868 | 0.928 |
| Decision Tree | 0.786 | 0.788 |
| *Baseline: always guess "no"* | *0.648* | *-* |

**In simple words:** a model that guessed "no" every time would be right 64.8% of the time. All three models did better than that, and Logistic Regression was the best at 87.8% accuracy.

**ROC-AUC** shows how well a model separates "yes" from "no" reviews. 0.5 is random guessing and 1.0 is perfect. Logistic Regression scored 0.946, which is very good.

## Best model in detail (Logistic Regression)
| Class | Precision | Recall | F1-score | Reviews in test set |
|---|---|---|---|---|
| no | 0.87 | 0.95 | 0.91 | 324 |
| yes | 0.89 | 0.74 | 0.81 | 176 |

## Conclusions
- The model finds "no" reviews better (95% found) than "yes" reviews (74% found). It misses about 1 in 4 positive reviews.
- The Decision Tree was the weakest. One shallow tree cannot use 2,000 text features well. Random Forest improves on it by combining many trees.
- The review text is likely the strongest signal, because people often say in their own words whether they would recommend the airline. I did not test this separately.

## Limitations
- The dataset is small (2,498 reviews, with 500 in the test set).
- "Yes" is the smaller group (35%).
- Next steps could be class weighting, cross-validation and tuning the models.

---

# Task 3: Exploratory Data Analysis (EDA)

## Goal
EDA means exploring a dataset to understand it, find patterns and trends, and spot unusual values, before building any model. This task asks for three things: statistical summaries with visualizations, correlations with key influencing factors, and a structured report.

## What the notebook contains
| Section | What it does |
|---|---|
| Statistical summary | Mean, median, minimum and maximum of the numeric columns, and counts for the category columns |
| Distributions | How review length, star ratings and reviews per year are spread |
| Group comparisons | Review length for yes vs no reviews, stars by traveller type, recommendation rate by seat type |
| Correlations | A correlation heatmap, and a seat-type vs traveller-type heatmap of recommendation rate |
| Key influencing factors | A Random Forest ranks which columns matter most for "recommended". Logistic Regression lists the words that push a review toward "yes" or "no". |
| Trends over time | Reviews per year, average stars per year and recommendation rate per year |
| Text analysis | The most common words in "yes" reviews and in "no" reviews |
| Key insights | Findings printed by code from the data, so they always match the real numbers |
| Conclusion and limitations | A summary and the weak points of the analysis |

## Key insights reported in the notebook
The notebook calculates these from the data (Section 11):
- The overall share of reviewers who recommend British Airways
- Median review length for "yes" and "no" reviews
- The seat type and traveller type with the highest and lowest recommendation rates
- The years with the most and fewest reviews
- The correlation of stars and of review length with the recommendation
- The most important feature for predicting a recommendation

## Limitations
- The dataset is small (about 2,500 reviews), so small groups give unstable averages.
- Correlation and feature importance show **patterns**, not cause and effect.
- `route`, `country` and `type_of_traveller` often do not match the review text, so results based on them should be treated with care.

---

## How to run the notebooks
1. Open a notebook in Google Colab (**File → Upload notebook**).
2. **Task 1** (`Task1_Data_Cleaning.ipynb`): upload the original Kaggle file (`British_Airway_Review.csv`) and run all cells in order.
3. **Task 2** (`Task2_Predictive_Modeling.ipynb`) and **Task 3** (`Task3_EDA.ipynb`): upload `Task1_Data_Cleaning.csv` and run all cells in order (**Runtime → Run all**).

## What I learned
- Cleaning data takes careful checking. `isnull()` showed no missing values, but the date format and text labels still needed fixing.
- A model should always be compared with a simple baseline, to know whether it is really learning anything.
- Analysis results are only as good as the data. Columns that do not match the text can make results misleading.

## Author
**Naveen**
Data Science Intern, Thiranex
