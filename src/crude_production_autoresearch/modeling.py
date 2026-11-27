"""Editable regression factory. Residual ensemble of LGBMRegressor, LGBM-ExtraTrees, HistGradientBoostingRegressor and XGBRegressor over persistence."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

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


class NativeLGBMPreprocessor(BaseEstimator, TransformerMixin):
    """Keep numeric NaNs native and cast categoricals to fixed pandas.Categorical."""

    def __init__(self, min_category_frequency=10):
        self.min_category_frequency = min_category_frequency

    def fit(self, X, y=None):
        self.all_cols_ = list(X.columns)
        self.cat_cols_ = set(X.select_dtypes(exclude='number').columns)
        self.cat_categories_ = {}
        self.frequent_cats_ = {}
        for col in self.all_cols_:
            if col not in self.cat_cols_:
                continue
            s = X[col].astype('string').fillna('__MISSING__')
            vc = s.value_counts()
            freq = sorted(vc[vc >= self.min_category_frequency].index.tolist())
            if '__MISSING__' not in freq and (s == '__MISSING__').any():
                freq.append('__MISSING__')
            if '__OTHER__' not in freq:
                freq.append('__OTHER__')
            self.frequent_cats_[col] = set(freq)
            self.cat_categories_[col] = freq
        return self

    def transform(self, X):
        data = {}
        for col in self.all_cols_:
            if col in self.cat_cols_:
                s = X[col].astype('string').fillna('__MISSING__')
                s = s.where(s.isin(self.frequent_cats_[col]), '__OTHER__')
                data[col] = pd.Categorical(s, categories=self.cat_categories_[col])
            else:
                arr = pd.to_numeric(X[col], errors='coerce').to_numpy(dtype=np.float64, copy=False)
                data[col] = np.where(np.isfinite(arr), arr, np.nan)
        return pd.DataFrame(data, index=X.index)


def build_model(columns, config):
    """Choose columns after feature creation, including new experimental columns."""
    lgbm = LGBMRegressor(
        objective='regression_l1',
        n_estimators=1200,
        learning_rate=0.025,
        num_leaves=45,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        cat_smooth=20.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    lgbm_et = LGBMRegressor(
        objective='regression_l1',
        extra_trees=True,
        n_estimators=1200,
        learning_rate=0.025,
        num_leaves=45,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        cat_smooth=20.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    hgb = HistGradientBoostingRegressor(
        loss='absolute_error',
        max_iter=1000,
        learning_rate=0.03,
        max_leaf_nodes=45,
        min_samples_leaf=40,
        l2_regularization=2.0,
        categorical_features='from_dtype',
        early_stopping=False,
        random_state=42,
    )
    xgb = XGBRegressor(
        objective='reg:absoluteerror',
        tree_method='hist',
        enable_categorical=True,
        n_estimators=900,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=40,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=4,
    )
    ensemble = VotingRegressor(
        estimators=[('lgbm', lgbm), ('lgbm_et', lgbm_et), ('hgb', hgb), ('xgb', xgb)],
        weights=[0.45, 0.25, 0.15, 0.15],
    )
    pipeline = Pipeline([
        ('prepare', FunctionTransformer(build_features, validate=False)),
        ('features', NativeLGBMPreprocessor(min_category_frequency=config['min_category_frequency'])),
        ('model', ensemble),
    ])
    return ResidualPersistenceRegressor(estimator=pipeline, baseline_col='last_prod_pet')
