
# NBA Draft & Career Prediction Dashboard

An interactive R Shiny application that uses historical NBA draft, combine, and college basketball data to predict draft position, classify draft tiers, project NBA career performance, and identify comparable historical players.

Developed as a collaborative Sports Analytics final project at the University of Colorado Boulder in Spring 2026.

## Project Overview

The NBA Draft requires teams to evaluate prospects using a combination of athletic measurements, college performance, and historical player outcomes. This project explores how machine learning can support that evaluation process.

The application allows users to enter prospect statistics and generate predictions using three analytical approaches:

- NBA Draft Combine measurements
- College basketball performance statistics
- Combined athletic and college performance data

## Dataset

The integrated dataset contains **788 historical player records and 69 variables**, combining information from multiple basketball datasets.

The dataset includes:

- NBA Draft Combine measurements
- College basketball performance statistics
- Advanced basketball efficiency metrics
- Historical NBA draft selections
- NBA career performance statistics

Data preparation involved sourcing, cleaning, merging, standardizing variables, and handling missing observations across multiple datasets.

## Machine Learning Models

| Model | Purpose |
|---|---|
| XGBoost | Predict numerical NBA draft position |
| Random Forest | Estimate draft tier probabilities |
| K-Nearest Neighbors (KNN) | Project NBA career performance using historical player data |

### XGBoost Regression

Predicts a prospect's expected draft position using athletic measurements, college statistics, or a combination of both.

The dashboard provides:

- Projected draft position
- Illustrative draft pick ranges
- Feature importance visualizations
- Historical player comparisons

### Random Forest Classification

Estimates the probability of a prospect falling into one of three draft categories:

- Lottery picks (1–14)
- Remaining first-round picks (15–30)
- Second-round picks (31–60)

### K-Nearest Neighbors

Uses standardized historical player features to estimate NBA career performance across multiple statistical categories, including:

- Points per game
- Rebounds per game
- Assists per game
- Win shares per 48 minutes
- Box Plus/Minus
- Value Over Replacement Player
- Career length
- Average minutes played

Users can adjust the number of nearest neighbors to explore how different neighborhood sizes affect career projections.

## Interactive Dashboard

The R Shiny application includes four primary sections:

1. **Enter Your Stats** — Input athletic measurements and college performance statistics.
2. **Combine Only Results** — Evaluate prospects using NBA Draft Combine measurements.
3. **College Only Results** — Evaluate prospects using college basketball statistics.
4. **Combined Results** — Evaluate prospects using both sources of information.

Historical player comparisons use standardized distances across selected features. Only historical records with observed values for every supplied similarity feature are eligible for comparison.



## Dashboard Preview

The following screenshots demonstrate the application using a hypothetical NBA draft prospect.

### Draft Position Prediction

XGBoost draft position prediction, illustrative pick range, feature importance, and historical player comparisons using combined college and combine statistics.

![Draft Position Prediction](draft-prediction.png)

### Prospect Input Interface

Users can enter athletic measurements and advanced college basketball statistics to generate customized predictions.

![Prospect Input Interface](Dashboard-Inputs.png)

### Draft Tier Classification

Random Forest classification estimates probabilities for lottery, remaining first-round, and second-round selections.

![Draft Tier Classification](Draft-tier-probabilities.png)

### NBA Career Projections

K-Nearest Neighbors estimates career performance using historical player data and adjustable neighborhood sizes.

![NBA Career Projections](Career-Projections.png)

![Additional Career Projections](Career-Projections-2.png)

## Technologies Used

- R
- Shiny
- Tidyverse
- XGBoost
- Random Forest
- FNN
- RStudio
- GitHub

## Repository Structure

| File | Description |
|---|---|
| `app.R` | Interactive R Shiny application |
| `final_data_final.csv` | Integrated historical player dataset |
| `final_models.rds` | Saved model and reference objects |
| `knn_model.rds` | Saved KNN career prediction model |
| `nathan_models.rds` | Additional saved model objects |
| `README.md` | Project documentation |

## Installation and Usage

### 1. Download the repository

Clone the repository or select **Code > Download ZIP** on GitHub.

### 2. Install the required R packages

Open RStudio and run:

```r
install.packages(c(
  "shiny",
  "tidyverse",
  "xgboost",
  "randomForest",
  "FNN"
))
```

### 3. Launch the application

Open the downloaded project folder in RStudio, set it as your working directory, and run:

```r
shiny::runApp()
```

The application will launch locally.

The repository includes pretrained model objects, so model retraining is not required to use the dashboard.

## My Contributions

My primary responsibility was developing the integrated dataset used across all three machine learning models.

My contributions included:

- Identifying and sourcing relevant basketball datasets.
- Cleaning and preparing historical player data.
- Integrating college basketball, NBA Draft Combine, draft selection, and NBA career statistics.
- Standardizing variables across multiple data sources.
- Handling missing and inconsistent observations.
- Creating the final analytical dataset of 788 player records and 69 variables.

Following the original course project, I also prepared the application for public portfolio use through data integrity checks, input validation, historical comparison improvements, and functional testing.

## Limitations

- Historical player records may contain missing observations or incomplete NBA careers.
- Draft outcomes and career performance depend on factors not captured in the available datasets.
- The application uses historical relationships that may not fully generalize to future draft classes.
- Illustrative draft ranges are not calibrated statistical prediction intervals.
- Career projection ranges describe historical neighbor variability rather than guaranteed future outcomes.
- Similarity comparisons reflect selected statistical features rather than complete player evaluations.

This application is intended for educational and exploratory analytics purposes, not as a definitive professional scouting tool.

## Project Contributors

Developed collaboratively at the University of Colorado Boulder.

- **Aiden Badalamenti**
- Nathan Muth
- Matthew Younce
- Carly Kienitz

**Course:** Sports Analytics  
**Semester:** Spring 2026
