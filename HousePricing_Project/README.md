# California Housing Price Prediction

An end-to-end supervised machine learning project that predicts **median
house value** from California housing district attributes. The project
uses Python, Pandas, NumPy, Matplotlib and Scikit-learn, and is
implemented in a Jupyter Notebook.

> **Scope:** This repository is specifically a California Housing Price
> Prediction project. It uses the California Housing dataset supplied as
> `housing.csv`. The model is trained on this dataset and should not be
> assumed to generalize to other locations or current real-estate
> markets.

## Table of Contents

-   [Project Overview](#project-overview)
-   [Objectives](#objectives)
-   [Dataset](#dataset)
-   [Project Workflow](#project-workflow)
-   [Models and Evaluation](#models-and-evaluation)
-   [Results](#results)
-   [Feature Importance](#feature-importance)
-   [Prediction Example](#prediction-example)
-   [Repository Structure](#repository-structure)
-   [Installation and Setup](#installation-and-setup)
-   [Running the Notebook](#running-the-notebook)
-   [Making Predictions on New Data](#making-predictions-on-new-data)
-   [Technologies Used](#technologies-used)
-   [Limitations](#limitations)
-   [Possible Future Improvements](#possible-future-improvements)
-   [Troubleshooting](#troubleshooting)

## Project Overview

The goal is to build a regression model that estimates the
`median_house_value` of a California housing district using the
available demographic, geographic and housing-related attributes.

This project covers the complete machine learning workflow:

1.  Load and inspect the dataset.
2.  Explore distributions and relationships in the data.
3.  Create training and test sets using stratified sampling based on
    median-income categories.
4.  Prepare numerical and categorical features.
5.  Train and compare multiple regression algorithms.
6.  Select a model using cross-validation.
7.  Evaluate the selected model on an untouched test set.
8.  Interpret feature importance and visualize predictions.
9.  Save the complete trained preprocessing-and-model pipeline.
10. Load the saved pipeline and predict values for new records.

## Objectives

-   Understand the structure and characteristics of the California
    Housing dataset.
-   Practice exploratory data analysis (EDA).
-   Handle missing numerical values and categorical features.
-   Build reproducible preprocessing workflows with `Pipeline` and
    `ColumnTransformer`.
-   Compare regression algorithms using cross-validation.
-   Evaluate generalization on unseen test data.
-   Interpret model behaviour using permutation feature importance.
-   Reuse a trained model for inference with Joblib.

## Dataset

The notebook expects a file named **`housing.csv`** in the same
directory as the notebook.

The dataset contains 20,640 records and 10 columns. The target column is
`median_house_value`; the remaining nine columns are used as input
features.

  -----------------------------------------------------------------------
  Column                  Description             Role
  ----------------------- ----------------------- -----------------------
  `longitude`             Geographic longitude of Input
                          the district            

  `latitude`              Geographic latitude of  Input
                          the district            

  `housing_median_age`    Median age of houses in Input
                          the district            

  `total_rooms`           Total number of rooms   Input
                          in the district         

  `total_bedrooms`        Total number of         Input
                          bedrooms in the         
                          district                

  `population`            District population     Input

  `households`            Number of households in Input
                          the district            

  `median_income`         Median income for the   Input
                          district                

  `ocean_proximity`       Categorical             Input
                          proximity-to-ocean      
                          grouping                

  `median_house_value`    Median house value for  **Target**
                          the district            
  -----------------------------------------------------------------------

The supplied dataset has missing values in `total_bedrooms`; the
notebook handles these through median imputation inside the numerical
preprocessing pipeline.

### Input and target

-   **Features (`X`):** the nine columns listed as Input.
-   **Target (`y`):** `median_house_value`.
-   **Problem type:** supervised learning --- regression.
-   **Target unit:** the dataset's house-value units (dollars in the
    California Housing data).

## Project Workflow

### 1. Exploratory Data Analysis

The notebook uses Pandas and Matplotlib to inspect and visualize the
data, including:

-   `head()`, `tail()`, `info()` and `describe()`
-   Missing-value checks
-   `ocean_proximity` category counts
-   Histograms of numerical attributes
-   Geographic distribution using longitude and latitude
-   Relationships and correlations involving `median_house_value`

EDA is used to understand distributions, identify missing data and
explore possible relationships before modeling.

### 2. Train/test split with income stratification

The notebook creates income categories from `median_income` using these
bins:

`[0, 1.5, 3.0, 4.5, 6.0, infinity]`

It then uses `StratifiedShuffleSplit` with a 20% test set and
`random_state=42`. The temporary income category is removed after
splitting.

The test set is held out for final evaluation. Preprocessing is fitted
within the training workflow rather than learned from the test data.

### 3. Preprocessing

The notebook combines separate numerical and categorical transformations
using Scikit-learn.

**Numerical features**

1.  `SimpleImputer(strategy="median")` fills missing values using
    medians learned from the training data.
2.  `StandardScaler()` standardizes numerical features.

**Categorical feature**

1.  `OneHotEncoder(handle_unknown="ignore")` converts `ocean_proximity`
    into numerical indicator columns and safely handles categories not
    seen during fitting.

**Composition**

-   `Pipeline` chains transformations and the estimator.
-   `ColumnTransformer` applies the numerical and categorical workflows
    to their respective columns.

Keeping preprocessing inside each model pipeline also ensures that
cross-validation learns transformations from each fold's training
portion, helping prevent preprocessing leakage.

### 4. Model training

Three regression algorithms are trained and compared:

-   **Linear Regression**
-   **Decision Tree Regressor**
-   **Random Forest Regressor**

The notebook selects the candidate with the lowest mean 10-fold
cross-validation RMSE.

### 5. Model evaluation

The selected model is evaluated on the held-out test set using:

-   **MAE (Mean Absolute Error):** average absolute difference between
    actual and predicted values. Lower is better.
-   **RMSE (Root Mean Squared Error):** square root of the average
    squared error; larger errors have a stronger effect. Lower is
    better.
-   **R² (Coefficient of Determination):** indicates how much variation
    in the target is explained by the model relative to a mean-baseline
    model. A value closer to 1 is generally better.

### 6. Model interpretation and visual analysis

The notebook includes:

-   **Permutation feature importance:** measures how much the selected
    model's test-set RMSE worsens when one input feature is shuffled.
    Larger positive values indicate greater reliance on that feature for
    predictive performance. This is not a measure of causation.
-   **Actual vs. predicted scatter plot:** compares test-set predictions
    with actual target values. The diagonal represents perfect
    predictions; points closer to it indicate smaller errors.

### 7. Model persistence and inference

The complete fitted preprocessing-and-model pipeline is saved with
Joblib as:

`house_price_model_pipeline.joblib`

Saving the full pipeline means new raw input records can go through the
same imputation, scaling and encoding steps before prediction. The
notebook demonstrates loading this artifact and predicting the value of
a new hypothetical California housing record.

## Models and Evaluation

The models are compared using **10-fold cross-validation** on the
training set with Scikit-learn's `neg_root_mean_squared_error` scoring.
Scikit-learn follows a higher-is-better scoring convention, so the
notebook negates the returned scores to display positive RMSE values.

The model with the lowest mean cross-validation RMSE is selected for
final evaluation on the held-out test set.

## Results

The following results are from the notebook run shared for this project.
Your values may differ if the dataset, package versions, random settings
or model configuration change.

### 10-fold cross-validation comparison

  Model                 Mean CV RMSE
  ------------------- --------------
  Random Forest            49,397.56
  Decision Tree            69,072.81
  Linear Regression        69,204.32

**Selected model:** Random Forest Regressor

### Held-out test-set metrics

  Metric          Result
  -------- -------------
  RMSE       \$47,197.67
  MAE        \$30,929.48
  R²              0.8291

An R² of 0.8291 means the model explains approximately 82.91% of the
variation in the target values in this test set, relative to a
mean-baseline model. It does **not** mean that 82.91% of individual
predictions are exactly correct.

The MAE indicates an average absolute error of approximately \$30,929 on
this test set. RMSE is higher because it penalizes larger errors more
strongly.

## Feature Importance

Permutation importance from the shared run ranked the original input
features as follows:

  Feature                  Increase in RMSE after shuffling
  ---------------------- ----------------------------------
  `median_income`                                 58,951.78
  `longitude`                                     44,180.03
  `latitude`                                      40,172.10
  `ocean_proximity`                               23,925.81
  `housing_median_age`                             7,061.81
  `population`                                     4,898.36
  `total_rooms`                                    2,521.13
  `total_bedrooms`                                 1,820.09
  `households`                                       558.90

In this run, median income and geographic coordinates had the largest
permutation importance. Importance scores describe the model's reliance
on features in this evaluation; they do not establish cause-and-effect
relationships.

## Prediction Example

The notebook demonstrates inference for a hypothetical record with the
following values:

  Feature                  Example value
  ---------------------- ---------------
  `longitude`                    -122.23
  `latitude`                       37.88
  `housing_median_age`                30
  `total_rooms`                    2,500
  `total_bedrooms`                   500
  `population`                     1,200
  `households`                       450
  `median_income`                    4.5
  `ocean_proximity`           `NEAR BAY`

The shared notebook run returned:

**Predicted median house value: \$257,718.00**

This is an example output from the fitted model, not an independently
verified market valuation.

## Repository Structure

A suggested repository layout is:

``` text
california-housing-price-prediction/
│
├── House_Price_Prediction_Full_ML_Project_Improved.ipynb
├── housing.csv
├── README.md
├── requirements.txt
├── .gitignore
│
├── screenshots/
│   ├── eda-histograms.png
│   ├── model-comparison.png
│   ├── feature-importance.png
│   ├── actual-vs-predicted.png
│   └── new-house-prediction.png
│
└── house_price_model_pipeline.joblib   # generated after running the notebook
```

The `screenshots/` folder and saved model file are suggested repository
contents. Add them if you want to publish those artifacts.

## Installation and Setup

### Prerequisites

-   Python 3.10 or later recommended
-   pip
-   Jupyter Notebook or JupyterLab
-   The `housing.csv` dataset file

### 1. Clone the repository

Replace the placeholder with your actual GitHub repository URL:

``` bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

Alternatively, download the repository as a ZIP and extract it.

### 2. Create a virtual environment (recommended)

**Windows PowerShell:**

``` powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**

``` bat
py -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Create a `requirements.txt` file with:

``` text
pandas
numpy
matplotlib
scikit-learn
joblib
jupyter
```

Then install:

``` bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

You can also install the packages directly:

``` bash
pip install pandas numpy matplotlib scikit-learn joblib jupyter
```

### 4. Place the dataset

Place `housing.csv` in the repository root, next to the notebook. The
notebook reads the file using:

``` python
housing = pd.read_csv("housing.csv")
```

If the file is in another folder, update the path in the notebook
accordingly.

## Running the Notebook

Start Jupyter:

``` bash
jupyter notebook
```

Or use JupyterLab:

``` bash
jupyter lab
```

Then:

1.  Open `House_Price_Prediction_Full_ML_Project_Improved.ipynb`.
2.  Confirm that `housing.csv` is in the expected location.
3.  Select the Python environment where the dependencies were installed.
4.  Choose **Kernel → Restart Kernel and Run All Cells** (menu wording
    may vary).
5.  Review the EDA charts, cross-validation comparison, test metrics,
    feature-importance chart, actual-vs-predicted plot and inference
    output.

The first full run can take some time, especially during 10-fold
cross-validation.

## Making Predictions on New Data

After running the notebook, the fitted pipeline is saved as
`house_price_model_pipeline.joblib`.

A new input must contain the same nine feature columns used during
training. Do not include `median_house_value`, because that is the value
being predicted.

Example:

``` python
import joblib
import pandas as pd

model = joblib.load("house_price_model_pipeline.joblib")

new_house = pd.DataFrame([{
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 30.0,
    "total_rooms": 2500.0,
    "total_bedrooms": 500.0,
    "population": 1200.0,
    "households": 450.0,
    "median_income": 4.5,
    "ocean_proximity": "NEAR BAY"
}])

prediction = model.predict(new_house)[0]
print(f"Predicted median house value: ${prediction:,.2f}")
```

The saved pipeline automatically applies the preprocessing
transformations learned during training. Keep the column names and data
meanings consistent with the training dataset.

### Optional: batch predictions from a CSV

Create an `input.csv` containing the nine feature columns and one or
more records. Then run:

``` python
import joblib
import pandas as pd

model = joblib.load("house_price_model_pipeline.joblib")

input_data = pd.read_csv("input.csv")
predictions = model.predict(input_data)

output_data = input_data.copy()
output_data["predicted_median_house_value"] = predictions
output_data.to_csv("output.csv", index=False)

print("Predictions saved to output.csv")
```

## Technologies Used

  -----------------------------------------------------------------------
  Technology                          Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Pandas                              Data loading, manipulation and
                                      analysis

  NumPy                               Numerical operations

  Matplotlib                          Data visualization

  Scikit-learn                        Preprocessing, model training,
                                      cross-validation and evaluation

  Joblib                              Saving and loading the fitted
                                      pipeline

  Jupyter Notebook                    Interactive development and
                                      documentation
  -----------------------------------------------------------------------

## Limitations

-   **Dataset target cap:** The dataset caps `median_house_value` at
    \$500,001. The model cannot learn the true variation among
    properties whose recorded target is at that ceiling.
-   **Limited attributes:** The available features do not include every
    property-specific detail, such as bathrooms, exact built-up area,
    property condition, renovations or amenities.
-   **Historical dataset:** The model does not receive live market
    information, inflation updates or current economic indicators.
-   **Geographic scope:** The model learns patterns from the California
    Housing dataset. Its performance should not be assumed to transfer
    to other regions.
-   **Prediction uncertainty:** The reported MAE and RMSE show that
    predictions have measurable errors. Outputs are estimates, not
    guaranteed property valuations.
-   **Feature importance interpretation:** Permutation importance
    describes predictive reliance in this experiment; it does not prove
    that a feature causes a change in house value.

## Possible Future Improvements

-   Tune Random Forest hyperparameters using `RandomizedSearchCV` or
    `GridSearchCV`.
-   Evaluate additional regression algorithms and compare them using the
    same validation strategy.
-   Analyze residuals and prediction errors across different price
    ranges.
-   Explore feature engineering, such as rooms per household or bedrooms
    per room, with care to avoid data leakage.
-   Add a simple web interface for interactive predictions.
-   Package the inference workflow as an API.
-   Monitor performance if the model is later used with newly collected,
    appropriately sourced California housing data.

## Troubleshooting

**`FileNotFoundError: housing.csv`**

-   Make sure `housing.csv` is in the same directory as the notebook.
-   Check the current working directory in Jupyter.
-   Update the CSV path if the dataset is stored elsewhere.

**`ModuleNotFoundError`**

Install the missing package in the active notebook environment. For
example:

``` python
%pip install pandas numpy matplotlib scikit-learn joblib
```

Restart the kernel after installation if necessary.

**Jupyter is using the wrong Python environment**

Activate the virtual environment before launching Jupyter, or register
it as a kernel:

``` bash
python -m pip install ipykernel
python -m ipykernel install --user --name california-housing --display-name "Python (California Housing)"
```

Then select **Python (California Housing)** as the notebook kernel.

**Prediction fails because of missing or unexpected columns**

-   Supply all nine input features.
-   Use the exact column names shown in the [Dataset](#dataset) section.
-   Do not include the target column in prediction input.
-   Ensure `ocean_proximity` uses a category represented in the dataset.
    The encoder ignores unknown categories, but that does not guarantee
    meaningful predictions for unfamiliar inputs.

**Cross-validation is slow or uses too many resources**

The notebook uses 10-fold cross-validation and parallel processing. On a
resource-constrained machine, reduce `cv=10` to `cv=5` or adjust
`n_jobs` to a smaller value (for example, `n_jobs=1`). If you change
these settings, report the changed evaluation setup accurately.

------------------------------------------------------------------------

## Acknowledgements

This project was built as a hands-on learning exercise to understand the
end-to-end regression workflow with Scikit-learn, from exploratory data
analysis and preprocessing to model evaluation, interpretation and
inference.

## License

No license is specified for this repository yet. Add a `LICENSE` file
only after choosing a license and confirming that you have the rights to
distribute the code and dataset. Check the dataset's own terms before
redistributing `housing.csv`.
