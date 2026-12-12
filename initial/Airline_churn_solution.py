# %%
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score


# %%

required_columns = [
    'id',
    'Gender',
    'Age',
    'Class',
    'Flight Distance',
    'Inflight wifi service',
    'Food and drink',
    'Inflight entertainment',
    'Departure Delay in Minutes',
    'satisfaction'
]


# %%
data=pd.read_csv('data/churn/train.csv',usecols=required_columns)
test=pd.read_csv('data/churn/test.csv',usecols=required_columns)

# %%
display(data.head())
print("Test Data Shape:", test.shape)
display(test.head())

# %%
display(data['satisfaction'].unique())
display(test['satisfaction'].unique())

# %%
data.columns

# %%
data.info()

# %%
import matplotlib.pyplot as plt

def clean(df):
    df = df.copy()
    # Gender: F / Female / M / Male -> Female / Male
    df['Gender'] = (df['Gender'].str.strip().str.lower()
                    .map({'f': 'Female', 'female': 'Female', 'm': 'Male', 'male': 'Male'}))
    # Class: "Eco" and "Economy" are the same cabin
    df['Class'] = (df['Class'].str.strip().str.lower()
                   .replace({'eco': 'economy'}).str.title())
    # Rating columns (0-5): text such as "Very Poor" -> 0, anything unparseable -> NaN
    for c in ['Inflight wifi service', 'Food and drink', 'Inflight entertainment']:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().str.lower()
                              .replace({'very poor': '0'}), errors='coerce')
    # Flight Distance: values like 6,566,000 km are impossible (a unit error, x1000)
    # df['Flight Distance'] = df['Flight Distance'].where(df['Flight Distance'] <= 20000,
                                                        # df['Flight Distance'] / 1000)
    # Flight Distance (int, kms): values above 20,000 km are a x1000 unit error
    df['Flight Distance'] = (df['Flight Distance']
                             .where(df['Flight Distance'] <= 20000, df['Flight Distance'] / 1000)
                             .round().astype(int))
    return df



# %%
def rename_encode_target(df, target_col, new_col, mapping):
    df = df.copy()

    # Rename target column
    df = df.rename(columns={target_col: new_col})

    # Encode target variable
    df[new_col] = df[new_col].map(mapping)

    return df


# %%

# Encode target variable
target_mapping = {
    'satisfied': 0,
    'neutral or dissatisfied': 1
}

data = rename_encode_target(data, 'satisfaction', 'cust_churn', target_mapping)
test = rename_encode_target(test, 'satisfaction', 'cust_churn', target_mapping)

fig, ax = plt.subplots(1, 2, figsize=(11, 3))
data['Flight Distance'].plot.box(ax=ax[0], vert=False, title='Flight Distance (before)')
train = clean(data)
train['Flight Distance'].plot.box(ax=ax[1], vert=False, title='Flight Distance (after)')
plt.tight_layout(); plt.show()

test = clean(test)
print(train.isna().sum()[lambda s: s > 0])
print(test.isna().sum()[lambda s: s > 0])


# %%
data.columns

# %%
display(data.head())
print("Test Data Shape:", test.shape)
display(test.head())

# %%


X, y = train.drop(columns=['id', 'cust_churn']), train['cust_churn']
# cat_cols = X.select_dtypes('object').columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'str']).columns.tolist()
num_cols = [c for c in X.columns if c not in cat_cols]

pre = ColumnTransformer([
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                      ('ohe', OneHotEncoder(handle_unknown='ignore',sparse_output=False))]), cat_cols),
    ('num', SimpleImputer(strategy='median'), num_cols)])

# models = {
#     'RandomForest': RandomForestClassifier(n_estimators=300, class_weight='balanced',
#                                            n_jobs=-1, random_state=42),
#     'HistGradientBoosting': HistGradientBoostingClassifier(learning_rate=0.05, max_iter=300,
#                                                            class_weight='balanced', random_state=42)}
models = {
    'RandomForest': RandomForestClassifier(
        n_estimators=300,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42
    ),

    'HistGradientBoosting': HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        class_weight='balanced',
        random_state=42
    )
}
pipes = {n: Pipeline([('pre', pre), ('clf', m)]) for n, m in models.items()}

cv = StratifiedKFold(5, shuffle=True, random_state=42)
scores = {n: cross_val_score(p, X, y, cv=cv, scoring='f1').mean() for n, p in pipes.items()}
print({n: round(s, 4) for n, s in scores.items()})
best_name = max(scores, key=scores.get)
print('Best model:', best_name)

# %%
cat_cols

# %%
num_cols

# %%
print(X.select_dtypes(include=['object', 'str']).columns)
print(X.select_dtypes(include=['object', 'str']).columns.tolist())

# %%


Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
best = pipes[best_name].fit(Xtr, ytr)
print('Hold-out F1:', round(f1_score(yva, best.predict(Xva)), 4))

imp = permutation_importance(best, Xva, yva, scoring='f1', n_repeats=5,
                             random_state=42, n_jobs=-1)
pd.Series(imp.importances_mean, index=X.columns).sort_values().plot.barh(
    title='Permutation importance (drop in F1)', figsize=(7, 4))
plt.tight_layout(); plt.show()

# %%
best = pipes[best_name].fit(X, y)          # refit on the full training data
submission_df = pd.DataFrame({'id': test['id'],
                              'cust_churn': best.predict(test[X.columns]).astype(int)})
print(submission_df.shape, submission_df['cust_churn'].value_counts(normalize=True).round(3).to_dict())
submission_df.head()


