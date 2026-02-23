# kaggle-house-prices

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Competition-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow)

Machine learning pipeline for predicting house sale prices using the [Kaggle House Prices competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) dataset.

---

## Aim of this project

Build a complete ML pipeline that covers EDA, feature engineering, preprocessing, model training, hyperparameter tuning, and submission generation for the Kaggle House Prices competition.

Models evaluated: Linear Regression, Random Forest, Gradient Boosting.

---

## Project Structure

```
kaggle-house-prices/
|
├── DATA/
│   ├── train.csv
│   └── test.csv
|
├── outputs/
│   ├── models/         # Saved model (.pkl)
│   ├── plots/          # EDA plots (.png)
│   └── submission/     # Kaggle submission (.csv)
|
├── src/
│   └── HousePricing_pipeline.py
|
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/moralesgomez-dev/kaggle-house-prices.git
cd kaggle-house-prices
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
.\.venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the data

Download the dataset from the [Kaggle competition page](https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data) and place `train.csv` and `test.csv` inside the `DATA/` folder.

### 5. Run the pipeline

```bash
python src/HousePricing_pipeline.py
```

---

## Pipeline Overview

The script runs the following steps in order:

- EDA: correlation analysis, distribution plots, ANOVA for categorical features, missing values summary
- Feature engineering: creates `TotalArea = GrLivArea + TotalBsmtSF + GarageArea`
- Preprocessing: column selection, median/mode imputation, standard scaling, one-hot encoding
- Model training: cross-validation with Linear Regression, Random Forest, and Gradient Boosting
- Hyperparameter tuning: RandomizedSearchCV on Gradient Boosting
- Model persistence: best model saved to `outputs/models/best_model.pkl`
- Submission: predictions saved to `outputs/submission/submission.csv`

---

## Key Features Selected

Based on correlation analysis and ANOVA F-test, the following features are used:

- Numerical: `OverallQual`, `GrLivArea`, `GarageCars`, `GarageArea`, `TotalBsmtSF`
- Engineered: `TotalArea`
- Excluded high-missing columns: `LotFrontage`, `Fence`, `Alley`, `PoolQC`

---

## Contributing

1. Fork the project
2. Create your branch (`git checkout -b feature/improvement`)
3. Commit your changes (`git commit -am 'Add improvement'`)
4. Push to the branch (`git push origin feature/improvement`)
5. Open a Pull Request

---

## Author

**AlejandroMoralesGomezDev**
- GitHub: [moralesgomez-dev](https://github.com/moralesgomez-dev)
- Kaggle: [moralesgomez](https://www.kaggle.com/moralesgomez)

---

## License

MIT License - see [LICENSE](LICENSE) for details.