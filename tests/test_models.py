"""
Smoke tests for training functionality.
Tests model factories and training pipeline without heavy computation.
"""

import pytest
import numpy as np
import tempfile
import os
from unittest.mock import patch, MagicMock

from src.models import (
    get_model_factory, get_clustering_factory, train_with_search,
    evaluate_clustering
)
from src.train import run_experiment, train_single_model


class TestModelFactories:
    """Test model factory functions."""
    
    def test_get_all_model_factories(self):
        """Test that all model factories work."""
        model_names = ['softmax', 'svm', 'linear_svm', 'random_forest', 'xgboost', 'lightgbm']
        
        for model_name in model_names:
            name, estimator, param_grid = get_model_factory(model_name)
            
            assert isinstance(name, str)
            assert hasattr(estimator, 'fit')
            assert isinstance(param_grid, dict)
            assert len(param_grid) > 0
    
    def test_invalid_model_name(self):
        """Test that invalid model name raises error."""
        with pytest.raises(ValueError, match="Unknown model"):
            get_model_factory('invalid_model')
    
    def test_clustering_factories(self):
        """Test clustering model factories."""
        clustering_names = ['kmeans', 'gmm']
        
        for model_name in clustering_names:
            config = get_clustering_factory(model_name)
            
            assert 'name' in config
            assert 'estimator_class' in config
            assert 'param_grid' in config
    
    def test_invalid_clustering_name(self):
        """Test that invalid clustering name raises error."""
        with pytest.raises(ValueError, match="Unknown clustering model"):
            get_clustering_factory('invalid_clustering')


class TestTrainingSearch:
    """Test training with hyperparameter search."""
    
    def setUp(self):
        """Set up test data."""
        self.X = np.random.random((100, 20))
        self.y = np.random.randint(0, 3, 100)
    
    def test_grid_search(self):
        """Test grid search functionality."""
        from sklearn.linear_model import LogisticRegression
        
        estimator = LogisticRegression(max_iter=100)
        param_grid = {'C': [0.1, 1.0]}
        
        best_estimator, results = train_with_search(
            estimator=estimator,
            param_grid=param_grid,
            X=self.X,
            y=self.y,
            search='grid',
            cv=2  # Minimal CV for speed
        )
        
        assert hasattr(best_estimator, 'predict')
        assert 'best_params' in results
        assert 'best_score' in results
        assert results['search_type'] == 'grid'
    
    def test_random_search(self):
        """Test random search functionality."""
        from sklearn.linear_model import LogisticRegression
        
        estimator = LogisticRegression(max_iter=100)
        param_grid = {'C': [0.01, 0.1, 1.0, 10.0]}
        
        best_estimator, results = train_with_search(
            estimator=estimator,
            param_grid=param_grid,
            X=self.X,
            y=self.y,
            search='random',
            cv=2,  # Minimal CV for speed
            n_iter=2  # Minimal iterations for speed
        )
        
        assert hasattr(best_estimator, 'predict')
        assert 'best_params' in results
        assert results['search_type'] == 'random'
    
    @patch('optuna.create_study')
    def test_optuna_search(self, mock_create_study):
        """Test Optuna search functionality."""
        # Mock Optuna study
        mock_study = MagicMock()
        mock_study.best_params = {'C': 1.0}
        mock_study.best_value = 0.85
        mock_study.trials = [MagicMock()]
        mock_create_study.return_value = mock_study
        
        from sklearn.linear_model import LogisticRegression
        
        estimator = LogisticRegression(max_iter=100)
        param_grid = {'C': [0.1, 1.0, 10.0]}
        
        best_estimator, results = train_with_search(
            estimator=estimator,
            param_grid=param_grid,
            X=self.X,
            y=self.y,
            search='optuna',
            cv=2,
            n_trials=2
        )
        
        assert hasattr(best_estimator, 'predict')
        assert results['search_type'] == 'optuna'
    
    def test_invalid_search_type(self):
        """Test that invalid search type raises error."""
        from sklearn.linear_model import LogisticRegression
        
        estimator = LogisticRegression(max_iter=100)
        param_grid = {'C': [0.1, 1.0]}
        
        with pytest.raises(ValueError, match="Unknown search strategy"):
            train_with_search(
                estimator=estimator,
                param_grid=param_grid,
                X=self.X,
                y=self.y,
                search='invalid_search'
            )


class TestClusteringEvaluation:
    """Test clustering evaluation functionality."""
    
    def test_evaluate_clustering(self):
        """Test clustering evaluation metrics."""
        from sklearn.cluster import KMeans
        
        X = np.random.random((100, 10))
        y_true = np.random.randint(0, 3, 100)
        
        # Fit clustering model
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        kmeans.fit(X)
        
        metrics = evaluate_clustering(kmeans, X, y_true)
        
        assert 'silhouette_score' in metrics
        assert 'adjusted_rand_score' in metrics
        assert 'normalized_mutual_info' in metrics
        assert 'purity' in metrics
        assert 'n_clusters' in metrics
        
        # Check metric ranges
        assert -1 <= metrics['silhouette_score'] <= 1
        assert 0 <= metrics['purity'] <= 1
        assert metrics['n_clusters'] == 3


class TestTrainingOrchestrator:
    """Test training orchestrator functionality."""
    
    @patch('src.data_features.load_mnist')
    @patch('src.utils.setup_mlflow')
    @patch('src.utils.log_mlflow_run')
    def test_run_experiment_basic(self, mock_log_mlflow, mock_setup_mlflow, mock_load_mnist):
        """Test basic experiment run."""
        # Mock data loading
        X = np.random.randint(0, 255, (100, 28, 28))
        y = np.random.randint(0, 10, 100)
        mock_load_mnist.return_value = (X, y)
        
        # Mock MLflow
        mock_setup_mlflow.return_value = "test_experiment_id"
        mock_log_mlflow.return_value = "test_run_id"
        
        config = {
            'models': ['softmax'],
            'feature_mode': 'pixels',
            'search': 'grid',
            'quick_search': True,  # Use reduced param grid
            'seed': 42
        }
        
        # Run experiment
        result = run_experiment(config)
        
        assert 'config' in result
        assert 'results' in result
        assert 'best_result' in result
        assert len(result['results']) > 0
    
    @patch('src.data_features.load_mnist')
    @patch('src.utils.setup_mlflow')
    @patch('src.utils.log_mlflow_run')
    def test_train_single_model(self, mock_log_mlflow, mock_setup_mlflow, mock_load_mnist):
        """Test training a single model."""
        # Mock data
        X_train = np.random.random((50, 784))
        y_train = np.random.randint(0, 3, 50)
        X_val = np.random.random((20, 784))
        y_val = np.random.randint(0, 3, 20)
        X_test = np.random.random((20, 784))
        y_test = np.random.randint(0, 3, 20)
        
        mock_log_mlflow.return_value = "test_run_id"
        
        config = {
            'quick_search': True,
            'seed': 42
        }
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Set up temporary artifacts directory
            os.environ['ARTIFACTS_DIR'] = tmpdir
            
            result = train_single_model(
                model_name='softmax',
                X_train=X_train, y_train=y_train,
                X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test,
                search_strategy='grid',
                feature_mode='pixels',
                feature_params={},
                data_hash='test_hash',
                config=config
            )
        
        assert 'model_name' in result
        assert 'training_time' in result
        assert 'metrics' in result
        assert 'best_params' in result
        assert result['model_name'] == 'softmax'


class TestModelIntegration:
    """Integration tests for model training."""
    
    def test_softmax_training_integration(self):
        """Test end-to-end softmax training."""
        # Create simple linearly separable data
        np.random.seed(42)
        X = np.random.random((100, 10))
        y = (X.sum(axis=1) > 5).astype(int)  # Simple binary classification
        
        name, estimator, param_grid = get_model_factory('softmax')
        
        # Use minimal param grid for speed
        param_grid = {'C': [0.1, 1.0]}
        
        best_estimator, results = train_with_search(
            estimator=estimator,
            param_grid=param_grid,
            X=X,
            y=y,
            search='grid',
            cv=2
        )
        
        # Test prediction
        y_pred = best_estimator.predict(X[:10])
        y_proba = best_estimator.predict_proba(X[:10])
        
        assert len(y_pred) == 10
        assert y_proba.shape == (10, 2)
        assert np.all((y_proba >= 0) & (y_proba <= 1))
        assert np.allclose(y_proba.sum(axis=1), 1.0)
    
    def test_random_forest_training_integration(self):
        """Test end-to-end random forest training."""
        np.random.seed(42)
        X = np.random.random((100, 10))
        y = np.random.randint(0, 3, 100)
        
        name, estimator, param_grid = get_model_factory('random_forest')
        
        # Use minimal param grid for speed
        param_grid = {
            'n_estimators': [10, 20],
            'max_depth': [3, 5]
        }
        
        best_estimator, results = train_with_search(
            estimator=estimator,
            param_grid=param_grid,
            X=X,
            y=y,
            search='grid',
            cv=2
        )
        
        # Test prediction
        y_pred = best_estimator.predict(X[:10])
        y_proba = best_estimator.predict_proba(X[:10])
        
        assert len(y_pred) == 10
        assert y_proba.shape == (10, 3)


if __name__ == "__main__":
    pytest.main([__file__])