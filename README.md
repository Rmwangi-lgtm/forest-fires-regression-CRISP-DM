# Forest Fires: Regression and Classification with CRISP-DM

A data science project that looks at what drives the size of forest fires, and tests how well regression and classification models can predict it. I follow the **CRISP-DM** process from start to finish, and I show the results in two **Tableau** dashboards.

**Tableau dashboards:** [View all dashboards and sheets on Tableau Public](https://public.tableau.com/app/profile/rosemary.wanjiru3281/viz/ForestFires_17969083275530/Understandingthefires)

## The problem

Wildfires are hard to predict. A forestry company wants to use past fires to decide where to send firefighters, when to issue alerts, and how to prevent damage. I use the UCI Forest Fires dataset to answer four questions:

1. Which conditions (weather, dryness, season, location) are linked to bigger fires?
2. Can I predict how large a fire will be?
3. Can I tell whether a recorded fire has a positive burned area (`area > 0`) or not?
4. What should the team do with the results?

## The data

- **Source:** UCI Forest Fires dataset (ID 162), created by Paulo Cortez and Aníbal Morais (University of Minho, 2007), from fires in the Montesinho natural park in Portugal.
- **Size:** 517 fires (513 after I remove 4 duplicate rows), with 12 input columns and 1 target.
- **Target:** `area`, the burned area in hectares. It is very skewed, and about half of the fires have a recorded area of exactly 0, so I model `log(1 + area)`.

| Column | Meaning |
|---|---|
| `X`, `Y` | Position of the fire on the park map (grid squares) |
| `month`, `day` | When the fire happened |
| `FFMC`, `DMC`, `DC`, `ISI` | Fire Weather Index scores (how dry and ready to burn the fuel is) |
| `temp`, `RH`, `wind`, `rain` | Temperature (°C), relative humidity (%), wind speed (km/h), rain (mm/m²) |
| `area` | Burned area in hectares (target) |

**Citation:** Cortez, P. and Morais, A. (2007). *A Data Mining Approach to Predict Forest Fires using Meteorological Data.* 13th EPIA Portuguese Conference on Artificial Intelligence.

## What I did

| CRISP-DM phase | Work in the notebook |
|---|---|
| Business understanding | Questions, goals and success criteria |
| Data understanding (EDA) | Summary statistics, missing values, duplicates, outliers, correlations, scatterplots, fires by month, day and location |
| Data preparation | Removed duplicates, log-transformed the target, made a `rain_yes` indicator and month dummy columns, 80/20 train-test split |
| Modeling | Baseline multiple linear regression, quadratic and interaction terms, Ridge and Lasso, logistic regression |
| Evaluation | R², adjusted R², AIC, BIC, residual plots, Q-Q plot, Cook's Distance, VIF, cross-validation |
| Deployment | Recommendations and next steps, plus data exported for Tableau |

## Key results

All regression scores are on the **log scale**, because the models predict `log(1 + area)`.

| Model | Test MSE | Test R² |
|---|---|---|
| Always predict the average | 1.693 | -0.013 |
| 1. Baseline (all features) | 1.573 | 0.059 |
| 2. + temperature squared | 1.546 | 0.074 |
| 3. + temperature squared + interactions | 1.583 | 0.053 |
| **4. Weather only + temperature squared** | **1.536** | **0.081** |
| Ridge | 1.601 | 0.042 |
| Lasso (alpha = 0.05) | 1.602 | 0.041 |

**Logistic regression** (`area > 0` or not): accuracy 0.65, precision 0.65, recall 0.72, F1 0.68 and ROC AUC 0.68 on the test split. In 5-fold cross-validation the accuracy is only **0.53**, which is almost the same as always guessing the most common class (0.52).

### What I found

- **The data is hard to model.** No single feature has a strong link with fire size (all correlations are below 0.08). The best regression model reaches a test R² of only about 0.08.
- **Extra terms did not help.** The squared and interaction terms improve the training fit but not the test results. The simplest weather-only model did best.
- **Regularization confirms the weak signal.** Ridge shrinks the coefficients hard, and the cross-validated Lasso removes every feature, so it just predicts the average.
- **Multicollinearity comes from the season.** The numeric features alone have low VIFs (all below 3), but the month columns and `DC` have very high VIFs, because the drought index rises through the year and the reference month (January) has only 2 fires.
- **Fires cluster in time and place.** About 7 in 10 fires happen in August and September, and a few grid squares, such as (8, 6) with 52 fires, have many more fires than the rest.
- **A few big fires are influential.** Cook's Distance flags 17 influential points, and I keep them because they are real events.

## Limitations

- Only 513 fires after cleaning, from one park, so the results may not apply elsewhere.
- No vegetation, elevation or distance-to-town data. Location is only the `X` and `Y` grid position.
- Every row is a fire that happened, so the models cannot predict whether a fire will start.
- Weather is recorded when the fire was logged, not before it started.
- With a test set of only 103 fires, one split is not very reliable, so I also use cross-validation.

## Recommendations

- **To estimate fire size:** use Ridge or the weather-only linear model on `log(1 + area)`, as a rough guide and not an exact prediction.
- **To support decisions:** use logistic regression only as a screening aid alongside expert judgement.
- **For the forestry team:** be extra ready in August and September, keep watching hot and dry days, and review the largest fires one by one.
- **Next step:** collect better data (vegetation, elevation, distance to towns, weather before each fire, and days with no fire). This will help more than a more complex model.

## Tableau dashboards

The dashboards use the files in `tableau_data/`, which the notebook creates in its last step.

- **Dashboard 1, Understanding the fires:** fires per month, burned area distribution, temperature against burned area, fire locations and correlations.
- **Dashboard 2, How well do the models work?:** model comparison, residuals, predicted against actual, the confusion matrix and odds ratios.

## Project structure

```
.
├── forest_fires_regression_lab.ipynb   # the full analysis (CRISP-DM)
├── forestfires.csv                     # the dataset
├── forestfires.names                   # dataset documentation
├── forest+fires.zip                    # original download (the notebook can extract the CSV from it)
├── tableau_data/                       # CSV files made for Tableau
│   ├── fires_tableau.csv
│   ├── model_comparison.csv
│   ├── regularization_results.csv
│   ├── regularization_coefficients.csv
│   ├── logistic_coefficients.csv
│   └── correlation_matrix_long.csv
├── requirements.txt
└── README.md
```

## How to run it

1. Clone the repository and open the folder.
2. Install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `forest_fires_regression_lab.ipynb` in Jupyter or VS Code. Keep `forestfires.csv` in the same folder as the notebook.
4. Choose **Restart & Run All**. I set `RANDOM_STATE = 42`, so the results are the same every time.

## Tools

Python, pandas, NumPy, matplotlib, seaborn, statsmodels, scikit-learn, SciPy, Jupyter, Tableau Public.

## Author

ROSEMARY MWANGI
