## Major Libraries
import pandas as pd
import os
## sklearn -- for pipeline and preprocessing
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn_features.transformers import DataFrameSelector

## Read the CSV file using absolute path relative to this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FILE_PATH = os.path.join(BASE_DIR, 'housing.csv')
df_housing = pd.read_csv(FILE_PATH)

df_housing['ocean_proximity'] = df_housing['ocean_proximity'].replace('<1H OCEAN', '1H OCEAN')

## Feature Engineering
df_housing['rooms_per_household'] = df_housing['total_rooms'] / df_housing['households']
df_housing['bedroms_per_rooms'] = df_housing['total_bedrooms'] / df_housing['total_rooms']
df_housing['population_per_household'] = df_housing['population'] / df_housing['households']

## Split the whole Dataset to Feature & Target
X = df_housing.drop(['median_house_value'], axis=1)
y = df_housing['median_house_value']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, shuffle=True, random_state=42)

num_cols = X_train.select_dtypes(include=['number']).columns
categ_cols = X_train.select_dtypes(exclude=['number']).columns

## Numerical pipeline
num_pipeline = Pipeline([
    ('selector', DataFrameSelector(num_cols)),
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

## Categorical pipeline
categ_pipeline = Pipeline(steps=[
    ('selector', DataFrameSelector(categ_cols)),
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('OHE', OneHotEncoder(handle_unknown='ignore'))
])

## Concatenate both pipelines
total_pipeline = FeatureUnion(transformer_list=[
    ('num_pipe', num_pipeline),
    ('categ_pipe', categ_pipeline)
])

## Fit and transform train dataset
X_train_final = total_pipeline.fit_transform(X_train)


def preprocess_new(X_new):
    '''This Function tries to process the new instances before predicted using Model'''
    X_new = X_new.copy()
    X_new['ocean_proximity'] = X_new['ocean_proximity'].replace('<1H OCEAN', '1H OCEAN')
    return total_pipeline.transform(X_new)