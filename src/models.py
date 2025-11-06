"""
Model factories, parameter grids, and training helpers for MNIST classification.
Supports Softmax, SVM, Random Forest, XGBoost, LightGBM with comprehensive hyperparameter search.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional, Union
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV, RandomizedSearchCV, RepeatedStratifiedKFold, cross_validate
)
from sklearn.metrics import accuracy_score, f1_score, make_scorer
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
import xgboost as xgb
import lightgbm as lgb
import optuna
from optuna.integration import XGBoostPruningCallback, LightGBMPruningCallback
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 42


def softmax() -> Tuple[str, LogisticRegression, Dict[str, List]]:
    """
    Softmax (multinomial logistic regression) model factory.
    
    Returns:
        Tuple of (model_name, estimator, param_grid)
    """
    estimator = LogisticRegression(
        multi_class='multinomial',
        solver='saga',
        max_iter=5000,
        random_state=SEED,
        n_jobs=-1
    )
    
    param_grid = {
        'C': [1e-4, 1e-3, 1e-2, 0.1, 1, 10],
        'penalty': ['l2', 'elasticnet'],
        'l1_ratio': [0.0, 0.3, 0.5],  # Only used with elasticnet
        'class_weight': [None, 'balanced']
    }
    
    return "softmax", estimator, param_grid


def svm(use_linear_svc: bool = False) -> Tuple[str, Union[SVC, CalibratedClassifierCV], Dict[str, List]]:
    """
    SVM model factory with option for LinearSVC + calibration for speed.
    
    Args:
        use_linear_svc: If True, use LinearSVC with calibration for faster training
        
    Returns:
        Tuple of (model_name, estimator, param_grid)
    """
    if use_linear_svc:
        # Faster option for large datasets
        base_svm = LinearSVC(random_state=SEED, max_iter=5000)
        estimator = CalibratedClassifierCV(base_svm, cv=3)
        param_grid = {
            'base_estimator__C': [0.1, 1, 10, 100],
            'base_estimator__class_weight': [None, 'balanced']
        }
        name = "linear_svm"
    else:
        # Full SVM with kernel options
        estimator = SVC(probability=True, random_state=SEED)
        param_grid = {
            'kernel': ['linear', 'rbf'],
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 1e-3, 1e-4],  # Only for rbf kernel
            'class_weight': [None, 'balanced']
        }
        name = "svm"
    
    return name, estimator, param_grid


def random_forest() -> Tuple[str, RandomForestClassifier, Dict[str, List]]:
    """
    Random Forest model factory.
    
    Returns:
        Tuple of (model_name, estimator, param_grid)
    """
    estimator = RandomForestClassifier(
        random_state=SEED,
        n_jobs=-1
    )
    
    param_grid = {
        'n_estimators': [100, 300, 500, 1000],
        'max_depth': [None, 10, 20, 40],
        'max_features': ['sqrt', 'log2', 0.2],
        'min_samples_leaf': [1, 2, 5, 10],
        'class_weight': [None, 'balanced']
    }
    
    return "random_forest", estimator, param_grid


def xgboost_model() -> Tuple[str, xgb.XGBClassifier, Dict[str, List]]:
    """
    XGBoost model factory.
    
    Returns:
        Tuple of (model_name, estimator, param_grid)
    """
    estimator = xgb.XGBClassifier(
        random_state=SEED,
        n_jobs=-1,
        eval_metric='mlogloss',
        early_stopping_rounds=50
    )
    
    param_grid = {
        'n_estimators': [100, 300, 500, 1000],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'max_depth': [3, 5, 7, 9],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.4, 0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.01, 0.1, 1],
        'reg_lambda': [0, 0.01, 0.1, 1],
        'min_child_weight': [1, 5, 10]
    }
    
    return "xgboost", estimator, param_grid


def lightgbm_model() -> Tuple[str, lgb.LGBMClassifier, Dict[str, List]]:
    """
    LightGBM model factory.
    
    Returns:
        Tuple of (model_name, estimator, param_grid)
    """
    estimator = lgb.LGBMClassifier(
        random_state=SEED,
        n_jobs=-1,
        objective='multiclass',
        metric='multi_logloss',
        early_stopping_rounds=50,
        verbose=-1
    )
    
    param_grid = {
        'n_estimators': [100, 300, 500, 1000],
        'learning_rate': [0.01, 0.03, 0.05, 0.1],
        'max_depth': [3, 5, 7, 9],
        'subsample': [0.6, 0.8, 1.0],
        'feature_fraction': [0.4, 0.6, 0.8, 1.0],
        'reg_alpha': [0, 0.01, 0.1, 1],
        'reg_lambda': [0, 0.01, 0.1, 1],
        'min_data_in_leaf': [1, 5, 10, 20]
    }
    
    return "lightgbm", estimator, param_grid


def kmeans_clustering(n_clusters_list: List[int] = None) -> Dict[str, Any]:
    """
    K-Means clustering model factory.
    
    Args:
        n_clusters_list: List of cluster numbers to try
        
    Returns:
        Dictionary with clustering configuration
    """
    if n_clusters_list is None:
        n_clusters_list = [10, 12, 15, 20]
    
    return {
        'name': 'kmeans',
        'estimator_class': KMeans,
        'param_grid': {
            'n_clusters': n_clusters_list,
            'n_init': [50],
            'random_state': [SEED]
        }
    }


def gmm_clustering(n_components_list: List[int] = None) -> Dict[str, Any]:
    """
    Gaussian Mixture Model clustering factory.
    
    Args:
        n_components_list: List of component numbers to try
        
    Returns:
        Dictionary with clustering configuration
    """
    if n_components_list is None:
        n_components_list = [10, 12, 15]
    
    return {
        'name': 'gmm',
        'estimator_class': GaussianMixture,
        'param_grid': {
            'n_components': n_components_list,
            'covariance_type': ['full', 'tied', 'diag'],
            'random_state': [SEED]
        }
    }


def train_with_search(estimator: Any, param_grid: Dict[str, List], 
                     X: np.ndarray, y: np.ndarray,
                     search: str = 'grid',
                     cv: Optional[Any] = None,
                     scoring: Union[str, List[str]] = ['accuracy', 'f1_macro'],
                     n_jobs: int = -1,
                     seed: int = SEED,
                     **search_kwargs) -> Tuple[Any, Dict[str, Any]]:
    """
    Train model with hyperparameter search.
    
    Args:
        estimator: Sklearn estimator
        param_grid: Parameter grid for search
        X: Training features
        y: Training targets
        search: Search strategy - 'grid', 'random', or 'optuna'
        cv: Cross-validation strategy
        scoring: Scoring metrics
        n_jobs: Number of parallel jobs
        seed: Random seed
        **search_kwargs: Additional arguments for search methods
        
    Returns:
        Tuple of (best_estimator, search_results)
    """
    if cv is None:
        cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=seed)
    
    logger.info(f"Training {estimator.__class__.__name__} with {search} search")
    logger.info(f"Parameter grid size: {_count_param_combinations(param_grid)}")
    
    if search == 'grid':
        return _grid_search(estimator, param_grid, X, y, cv, scoring, n_jobs, **search_kwargs)
    elif search == 'random':
        return _random_search(estimator, param_grid, X, y, cv, scoring, n_jobs, seed, **search_kwargs)
    elif search == 'optuna':
        return _optuna_search(estimator, param_grid, X, y, cv, scoring, seed, **search_kwargs)
    else:
        raise ValueError(f"Unknown search strategy: {search}")


def _grid_search(estimator, param_grid, X, y, cv, scoring, n_jobs, **kwargs):
    """Perform grid search."""
    search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        refit='accuracy' if isinstance(scoring, list) else scoring,
        n_jobs=n_jobs,
        return_train_score=True,
        **kwargs
    )
    
    search.fit(X, y)
    
    results = {
        'best_params': search.best_params_,
        'best_score': search.best_score_,
        'cv_results': search.cv_results_,
        'search_type': 'grid'
    }
    
    return search.best_estimator_, results


def _random_search(estimator, param_grid, X, y, cv, scoring, n_jobs, seed, **kwargs):
    """Perform randomized search."""
    n_iter = kwargs.pop('n_iter', 50)
    
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_grid,
        n_iter=n_iter,
        cv=cv,
        scoring=scoring,
        refit='accuracy' if isinstance(scoring, list) else scoring,
        n_jobs=n_jobs,
        random_state=seed,
        return_train_score=True,
        **kwargs
    )
    
    search.fit(X, y)
    
    results = {
        'best_params': search.best_params_,
        'best_score': search.best_score_,
        'cv_results': search.cv_results_,
        'search_type': 'random',
        'n_iter': n_iter
    }
    
    return search.best_estimator_, results


def _optuna_search(estimator, param_grid, X, y, cv, scoring, seed, **kwargs):
    """Perform Optuna-based search (best for gradient boosting models)."""
    n_trials = kwargs.pop('n_trials', 100)
    timeout = kwargs.pop('timeout', None)
    
    def objective(trial):
        # Sample parameters from distributions
        params = {}
        for param_name, param_values in param_grid.items():
            if isinstance(param_values[0], (int, np.integer)):
                params[param_name] = trial.suggest_int(param_name, min(param_values), max(param_values))
            elif isinstance(param_values[0], (float, np.floating)):
                params[param_name] = trial.suggest_float(param_name, min(param_values), max(param_values))
            else:
                params[param_name] = trial.suggest_categorical(param_name, param_values)
        
        # Create estimator with suggested parameters
        est = estimator.__class__(**{**estimator.get_params(), **params})
        
        # Cross-validation
        scores = cross_validate(est, X, y, cv=cv, scoring='accuracy', n_jobs=1)
        return scores['test_score'].mean()
    
    # Create study
    study = optuna.create_study(
        direction='maximize',
        sampler=optuna.samplers.TPESampler(seed=seed),
        pruner=optuna.pruners.MedianPruner()
    )
    
    # Optimize
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    
    # Train best model
    best_params = study.best_params
    best_estimator = estimator.__class__(**{**estimator.get_params(), **best_params})
    best_estimator.fit(X, y)
    
    results = {
        'best_params': best_params,
        'best_score': study.best_value,
        'study': study,
        'search_type': 'optuna',
        'n_trials': len(study.trials)
    }
    
    return best_estimator, results


def _count_param_combinations(param_grid: Dict[str, List]) -> int:
    """Count total parameter combinations in grid."""
    count = 1
    for values in param_grid.values():
        count *= len(values)
    return count


def evaluate_clustering(estimator, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """
    Evaluate clustering performance.
    
    Args:
        estimator: Fitted clustering estimator
        X: Features
        y_true: True labels (for purity calculation)
        
    Returns:
        Dictionary of clustering metrics
    """
    from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
    
    # Get cluster predictions
    y_pred = estimator.predict(X)
    
    # Calculate metrics
    metrics = {
        'silhouette_score': silhouette_score(X, y_pred),
        'adjusted_rand_score': adjusted_rand_score(y_true, y_pred),
        'normalized_mutual_info': normalized_mutual_info_score(y_true, y_pred),
        'n_clusters': len(np.unique(y_pred))
    }
    
    # Calculate purity (map each cluster to most frequent true label)
    cluster_labels = np.unique(y_pred)
    purity_sum = 0
    
    for cluster in cluster_labels:
        cluster_mask = y_pred == cluster
        if np.sum(cluster_mask) > 0:
            cluster_true_labels = y_true[cluster_mask]
            most_frequent = np.bincount(cluster_true_labels).argmax()
            purity_sum += np.sum(cluster_true_labels == most_frequent)
    
    metrics['purity'] = purity_sum / len(y_true)
    
    return metrics


def get_model_factory(model_name: str) -> Tuple[str, Any, Dict[str, List]]:
    """
    Get model factory by name.
    
    Args:
        model_name: Name of the model
        
    Returns:
        Tuple of (name, estimator, param_grid)
    """
    factories = {
        'softmax': softmax,
        'svm': svm,
        'linear_svm': lambda: svm(use_linear_svc=True),
        'random_forest': random_forest,
        'xgboost': xgboost_model,
        'lightgbm': lightgbm_model
    }
    
    if model_name not in factories:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(factories.keys())}")
    
    return factories[model_name]()


def get_clustering_factory(model_name: str) -> Dict[str, Any]:
    """
    Get clustering factory by name.
    
    Args:
        model_name: Name of the clustering model
        
    Returns:
        Clustering configuration dictionary
    """
    factories = {
        'kmeans': kmeans_clustering,
        'gmm': gmm_clustering
    }
    
    if model_name not in factories:
        raise ValueError(f"Unknown clustering model: {model_name}. Available: {list(factories.keys())}")
    
    return factories[model_name]()


if __name__ == "__main__":
    # Test the module
    print("Testing models.py...")
    
    # Test model factories
    models = ['softmax', 'svm', 'random_forest', 'xgboost', 'lightgbm']
    
    for model_name in models:
        try:
            name, estimator, param_grid = get_model_factory(model_name)
            print(f"{name}: {estimator.__class__.__name__}, {len(param_grid)} params")
        except Exception as e:
            print(f"Error with {model_name}: {e}")
    
    # Test clustering factories
    clustering_models = ['kmeans', 'gmm']
    
    for model_name in clustering_models:
        try:
            config = get_clustering_factory(model_name)
            print(f"{config['name']}: {config['estimator_class'].__name__}")
        except Exception as e:
            print(f"Error with {model_name}: {e}")
    
    print("models.py test completed!")