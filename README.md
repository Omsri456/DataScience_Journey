s# Data Science Journey

A hands-on collection of notebooks and datasets covering the foundational stages
of learning data science with Python.

## Contents

| Folder | Focus | Link |
| --- | --- | --- |
| Pandas and Data Cleaning | Data structures, DataFrames, filtering, cleaning, preprocessing, and feature extraction | [Open folder](./Pandas_and_DataCLeaning/) |
| Statistics | Descriptive statistics and statistical inference | [Open folder](./Statistics/) |
| Data Visualization | Visualization practice and an IPL capstone project | [Open folder](./DataVisualization/) |

## Learning Modules

### [Pandas and Data Cleaning](./Pandas_and_DataCLeaning/)

This module introduces practical data manipulation and preparation workflows:

- [Core Data Structures](./Pandas_and_DataCLeaning/CoreDataStructures.ipynb)
- [Creating DataFrames](./Pandas_and_DataCLeaning/Creating%20DataFrames.ipynb)
- [Data Selection and Filtering](./Pandas_and_DataCLeaning/Data%20Selection%20and%20Filtering.ipynb)
- [Data Cleaning and Preprocessing](./Pandas_and_DataCLeaning/DataCleaning%20%26%20Preprocessing.ipynb)
- [Feature Extraction](./Pandas_and_DataCLeaning/FeatureExtraction.ipynb)

Supporting datasets include CSV, JSON, and Excel examples such as the Iris,
anime, actors, and data-cleaning datasets.

### [Statistics](./Statistics/)

This module covers the statistical concepts used to understand and interpret
data:

- [Descriptive Statistics](./Statistics/Descriptive_Statistics.ipynb)
- [Statistical Inference](./Statistics/Statistical_Inference.ipynb)
- [Statistics Practice](./Statistics/Untitled1.ipynb)

### [Data Visualization](./DataVisualization/)

This module applies visualization techniques to a cricket dataset:

- [IPL Capstone Project](./DataVisualization/IPL_Capstone_Project.ipynb)
- [IPL Dataset](./DataVisualization/IPL.csv)

## Getting Started

### Prerequisites

- Python 3.9 or later
- Jupyter Notebook or JupyterLab
- Common data-science packages such as `pandas`, `numpy`, `matplotlib`, and
  `seaborn`

### Setup

1. Clone the repository:

   ```bash
   git clone https://github.com/Omsri456/DataScience_Journey.git
   cd DataScience_Journey
   ```

2. Create and activate a virtual environment:

   **Windows PowerShell**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the core packages:

   ```bash
   pip install jupyter pandas numpy matplotlib seaborn openpyxl
   ```

4. Start Jupyter:

   ```bash
   jupyter notebook
   ```

5. Open a module folder and run the notebooks in the order that best matches
   your learning goals.

## Repository Notes

- Jupyter checkpoint directories are excluded through
  [`.gitignore`](./.gitignore).
- The datasets in this repository are included for learning and demonstration.
- Notebook outputs may vary depending on package versions and execution order.

## Learning Goals

By working through this repository, you can practice:

- Loading and inspecting structured datasets
- Selecting, filtering, cleaning, and transforming data
- Building a foundation in descriptive and inferential statistics
- Creating visualizations for exploratory data analysis
- Applying data-science concepts in a small capstone project

## License

No license has been specified for this project yet.
