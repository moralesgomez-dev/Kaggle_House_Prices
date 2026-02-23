# IMPORTS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from scipy.stats import f_oneway
import joblib
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

# PATHS
PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "outputs")
PLOTS_PATH = os.path.join(OUTPUT_PATH, "plots")
MODELS_PATH = os.path.join(OUTPUT_PATH, "models")
SUBMISSION_PATH = os.path.join(OUTPUT_PATH, "submission")
DATA_ROOT= os.path.join(PROJECT_ROOT, "DATA")

# LOAD DATA
train_data = pd.read_csv(os.path.join(DATA_ROOT, 'train.csv'))
test_data = pd.read_csv(os.path.join(DATA_ROOT, 'test.csv'))

# UTILS
def save_plot(title):
    safe_title = title.replace(" ", "_").replace("/", "_")
    filename = os.path.join(PLOTS_PATH, f"{safe_title}.png")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Graph saved: {filename}")

# EXPLORATORY DATA ANALYSIS (EDA)

exploration_data = train_data.copy()

sns.set_style("whitegrid")
TITLE_KW = dict(fontsize=16, fontweight='bold')

exploration_data.columns
exploration_data.shape 
exploration_data.describe() 
exploration_data.info()

# Numerical vs Categorical Features
exploration_data_num = exploration_data.select_dtypes(include="number")
exploration_data_cat = exploration_data.select_dtypes(include="object")

# Correlation Analysis - Numerical Features
mat_corr = exploration_data_num.corr()

f, ax = plt.subplots(figsize=(12,9))
sns.heatmap(mat_corr, vmax=.8, square=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix - Numerical Features", **TITLE_KW)
save_plot("Correlation Matrix - Numerical Features")

# Top Correlated Features With SalePrice

top_corr = mat_corr['SalePrice'].abs().sort_values(ascending=False)[1:11]
top_features = top_corr.index.tolist()

top_corr_matrix = exploration_data_num[top_features + ['SalePrice']].corr()
f, ax = plt.subplots(figsize=(12, 9))
sns.heatmap(top_corr_matrix, annot=True, fmt='.2f', cmap="coolwarm", center=0, square=True)
plt.title("Top Correlated Features with SalePrice", **TITLE_KW)
save_plot("Top Correlated Features with SalePrice")

# Distribution of Key Numerical Features
cols_corr = ["SalePrice", "OverallQual", "GrLivArea", "GarageCars", "GarageArea", "TotalBsmtSF", "1stFlrSF", "FullBath", "TotRmsAbvGrd", "YearBuilt", "YearRemodAdd"]
exploration_data_num[cols_corr].hist(figsize=(16, 12), bins=30)

sns.pairplot(exploration_data_num[cols_corr], size=2.5)
plt.suptitle("Pairplot of Key Numerical Features", y=1.02, **TITLE_KW)
save_plot("Pairplot - Key Numerical Features")


# Categorical Feature Importance (ANOVA F-test)
cat_correlation = {}
for col in exploration_data_cat.columns:
    groups = [group['SalePrice'].values for name, group in exploration_data.groupby(col)]
    f_stat, p_value = f_oneway(*groups)
    cat_correlation[col] = f_stat

top_cat_features = sorted(cat_correlation.items(), key=lambda x: x[1], reverse=True)[:10]
top_cat_names = [feature[0] for feature in top_cat_features]

# SalePrice vs Most Important Categorical Features
fig, axes = plt.subplots(nrows=3, ncols=4, figsize=(20, 15))
axes = axes.flatten()

for i, feature in enumerate(top_cat_names):
    sns.barplot(data=exploration_data, x=feature, y=exploration_data["SalePrice"], ax=axes[i], palette="vlag", hue=feature, legend=False, errorbar=None)
    axes[i].set_title(feature)
    axes[i].tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.suptitle("Average Sale Price by Top Categorical Features", y=1.02, **TITLE_KW)
save_plot("Average Sale Price by Top Categorical Features")

# OTHER GRAPHICS: Additional Visual Analysis
plt.figure(figsize=(12, 6))
sns.boxplot(data=exploration_data, x='Neighborhood', y='SalePrice', palette="vlag", hue='Neighborhood', legend=False)
plt.title('Sale Price Distribution by Neighborhood', **TITLE_KW)
plt.xticks(rotation=45)
save_plot("Sale Price Distribution by Neighborhood")

# SalePrice vs KitchenQuality
plt.figure(figsize=(12, 6))
sns.scatterplot(data=exploration_data, x='KitchenQual', y='SalePrice', alpha=0.8, palette="vlag", hue='KitchenQual', legend=False)
plt.title('Average Sale Price by Kitchen Quality', **TITLE_KW)
plt.xlabel('Kitchen Quality')
plt.ylabel('Average Sale Price')
plt.xticks(['Ex', 'Gd', 'TA', 'Fa'], ['Excellent', 'Good', 'Typical/Average', 'Fair'])
save_plot("Average Sale Price by Kitchen Quality")

# SalePrice by Neighborhood Segmented by Overall Quality
plt.figure(figsize=(15,7))
sns.boxplot(data=exploration_data, x='Neighborhood', y='SalePrice', hue='OverallQual', palette='vlag')
plt.xticks(rotation=90)
plt.xlabel('Neighborhood')
plt.ylabel('Sale Price')
plt.legend(title='Overall Quality', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.title('SalePrice vs Neighborhood Segmented by Overall Quality', **TITLE_KW)
plt.tight_layout()
save_plot("SalePrice vs Neighborhood Segmented by Overall Quality")

# Feature Engineering - TotalArea
exploration_data['TotalArea'] = exploration_data['GrLivArea'] + exploration_data['TotalBsmtSF'] + exploration_data['GarageArea']

new_feature_corr = exploration_data[['TotalArea', 'SalePrice']].corr()

plt.figure(figsize=(10, 6))
sns.scatterplot(data=exploration_data, x='TotalArea', y='SalePrice', alpha=0.8)
plt.title('SalePrice vs TotalArea', **TITLE_KW)
plt.xlabel('Total Area')
plt.ylabel('Sale Price')
save_plot("SalePrice vs TotalArea")

# Missing Values Overview
missing_values = exploration_data.isna().sum()
missing_percent = (exploration_data.isna().sum() / len(exploration_data)) * 100
missing_summary = pd.DataFrame({
    'Missing_Count': missing_values,
    'Percentage': missing_percent
})
missing_summary = missing_summary[missing_summary['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
print(missing_summary)

# EDA Conclusions & Assumptions
# Based on the exploratory analysis, the following assumptions and decisions will guide the modeling phase:
# 1. The strongest numerical predictors of SalePrice are: OverallQual, GrLivArea, GarageCars, GarageArea, TotalBsmtSF, 1stFlrSF, FullBath, TotRmsAbvGrd, YearBuilt, YearRemodAdd, Engineered feature: TotalArea
# These variables will be prioritized during feature selection and modeling.
# 2. The most relevant categorical features according to ANOVA F-test are: ExterQual, KitchenQual, BsmtQual, GarageFinish, Foundation, CentralAir, HeatingQC, Neighborhood, GarageType, BsmtExposure
# These features contain strong explanatory power and must be retained.
# 3. Several variables contain a high percentage of missing values. Columns with more than 15% missing values will be considered for removal.
# Remaining missing values will be imputed: Numerical features → median / Categorical features → most frequent
# 4. Feature Engineering → A new variable has been created: TotalArea = GrLivArea + TotalBsmtSF + GarageArea
# This feature shows strong correlation with SalePrice and will be included in the final model.
# 5. Numerical features show very different scales and distributions → Standardization is required.
# Categorical features will be encoded using One-Hot Encoding.
# 6. Modeling Assumptions
# The problem is a supervised regression task. Performance will be evaluated using RMSE.
# Initial baseline models will include: Linear Regression, Random Forest and Gradient Boosting

# TRANSFORMERS & PIPELINE
class ColumnSelector(BaseEstimator, TransformerMixin):
    def __init__(self, important_columns=None, exclude_columns=None, add_important_columns=False):
        self.important_columns = important_columns or []
        self.exclude_columns = exclude_columns or []
        self.add_important_columns = add_important_columns

    def fit(self, X, y=None): return self

    def transform(self, X):
        X = X.copy()
        X = X.drop(columns=[c for c in self.exclude_columns if c in X.columns])
        if self.add_important_columns:
            X = X[[c for c in self.important_columns if c in X.columns]]
        return X

class NewFeatureHousePricing(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = X.copy()
        X["TotalArea"] = X["GrLivArea"] + X["TotalBsmtSF"] + X["GarageArea"]
        return X

class TypeImputer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.num_cols = X.select_dtypes(include=["int64","float64"]).columns
        self.cat_cols = X.select_dtypes(include=["object"]).columns
        self.num_imp = SimpleImputer(strategy="median").fit(X[self.num_cols])
        self.cat_imp = SimpleImputer(strategy="most_frequent").fit(X[self.cat_cols])
        return self

    def transform(self, X):
        X = X.copy()
        X[self.num_cols] = self.num_imp.transform(X[self.num_cols])
        X[self.cat_cols] = self.cat_imp.transform(X[self.cat_cols])
        return X

class AutoScalerEncoder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.num_cols = X.select_dtypes(include=["int64","float64"]).columns
        self.cat_cols = X.select_dtypes(include=["object"]).columns
        self.scaler = StandardScaler().fit(X[self.num_cols])
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(X[self.cat_cols])
        return self

    def transform(self, X):
        X = X.copy()
        num = pd.DataFrame(self.scaler.transform(X[self.num_cols]), columns=self.num_cols, index=X.index)
        cat = pd.DataFrame(self.encoder.transform(X[self.cat_cols]),
                           columns=self.encoder.get_feature_names_out(self.cat_cols),
                           index=X.index)
        return pd.concat([num, cat], axis=1)

train_set = train_data.copy()
X_train = train_set.drop('SalePrice', axis=1)
y_train = train_set['SalePrice']

important_cols = ["OverallQual","GrLivArea","GarageCars","GarageArea","TotalBsmtSF"]
exclude_cols = ["LotFrontage","Fence","Alley","PoolQC"]

def make_pipeline(model):
    return Pipeline([
        ("col_selector", ColumnSelector(important_cols, exclude_cols)),
        ("new_features", NewFeatureHousePricing()),
        ("imputer", TypeImputer()),
        ("scaler_encoder", AutoScalerEncoder()),
        ("model", model)
    ])

pipes = {
    "Linear": make_pipeline(LinearRegression()),
    "RF": make_pipeline(RandomForestRegressor(random_state=42)),
    "GB": make_pipeline(GradientBoostingRegressor(random_state=42))
}

# CROSS-VALIDATION
for name, pipe in pipes.items():
    rmse = np.sqrt(-cross_val_score(pipe, X_train, y_train, cv=5, scoring="neg_mean_squared_error"))
    print(name, rmse.mean())

# HYPERPARAMETER TUNING
param_grid = {
    "model__n_estimators":[100,200],
    "model__learning_rate":[0.05,0.1]
}

search = RandomizedSearchCV(pipes["GB"], param_grid, cv=5,
                            scoring="neg_mean_squared_error", n_jobs=-1)
search.fit(X_train,y_train)

# MODEL PERSISTENCE
model_file = os.path.join(MODELS_PATH, "best_model.pkl")
joblib.dump(search.best_estimator_, model_file)
print(f"Best model saved to: {model_file}")

# PREDICTIONS & SUBMISSION
model = joblib.load(model_file)
preds = model.predict(test_data)

submission = pd.DataFrame({
    "Id": test_data["Id"],
    "SalePrice": preds
})

submission_file = os.path.join(SUBMISSION_PATH, "submission.csv")
submission.to_csv(submission_file, index=False)
print(f"Submission saved to: {submission_file}")
