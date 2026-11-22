"""Editable regression factory. Residual LGBMRegressor over persistence with L1 objective."""
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from .features import build_features


class ResidualPersistenceRegressor(BaseEstimator, RegressorMixin):
    """Fit an estimator on (y - baseline) and invert by adding baseline at prediction."""

    def __init__(self, estimator, baseline_col='last_prod_pet'):
        self.estimator = estimator
        self.baseline_col = baseline_col

    def _extract_baseline(self, X):
        values = np.asarray(X[self.baseline_col], dtype=np.float64)
        return np.where(np.isfinite(values), values, 0.0)

    def fit(self, X, y):
        baseline = self._extract_baseline(X)
        residual_target = np.asarray(y, dtype=np.float64) - baseline
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, residual_target)
        return self

    def predict(self, X):
        baseline = self._extract_baseline(X)
        preds = baseline + self.estimator_.predict(X)
        return np.maximum(preds, 0.0)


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
    pipeline = Pipeline([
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
    return ResidualPersistenceRegressor(estimator=pipeline, baseline_col='last_prod_pet')
