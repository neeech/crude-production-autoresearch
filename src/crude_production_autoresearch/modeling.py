"""Editable regression factory. LGBMRegressor with L1 objective and train-fitted preprocessing."""
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .features import build_features


def build_model(columns, config):
    """Choose columns after feature creation, including new experimental columns."""
    encoder = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('encode', OneHotEncoder(handle_unknown='infrequent_if_exist',
                                 min_frequency=config['min_category_frequency'])),
    ])
    numbers = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True)),
    ])
    transform = ColumnTransformer([
        ('categorical', encoder, make_column_selector(dtype_exclude='number')),
        ('numeric', numbers, make_column_selector(dtype_include='number')),
    ], sparse_threshold=1.0)
    return Pipeline([
        ('prepare', FunctionTransformer(build_features, validate=False)),
        ('features', transform),
        ('model', LGBMRegressor(
            objective='regression_l1',
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=4,
            verbosity=-1,
        )),
    ])
