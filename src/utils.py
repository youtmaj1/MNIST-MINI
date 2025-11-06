"""
Utility functions for seed setting, pipeline persistence, and MLflow logging.
Provides common functionality across the MNIST project.
"""

import os
import random
import hashlib
import json
import pickle
from typing import Any, Dict, List, Optional, Union
from datetime import datetime
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import mlflow.pyfunc
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # Set TensorFlow seed if available
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    # Set PyTorch seed if available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    logger.info(f"Set all random seeds to {seed}")


def save_pipeline(pipeline: Union[Pipeline, BaseEstimator], path: str) -> str:
    """
    Save ML pipeline to disk using joblib.
    
    Args:
        pipeline: Trained pipeline or estimator
        path: Path to save the pipeline
        
    Returns:
        Path where pipeline was saved
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(pipeline, path)
    logger.info(f"Saved pipeline to {path}")
    return path


def load_pipeline(path: str) -> Union[Pipeline, BaseEstimator]:
    """
    Load ML pipeline from disk.
    
    Args:
        path: Path to load the pipeline from
        
    Returns:
        Loaded pipeline or estimator
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Pipeline file not found: {path}")
    
    pipeline = joblib.load(path)
    logger.info(f"Loaded pipeline from {path}")
    return pipeline


def compute_data_hash(X: np.ndarray, y: np.ndarray) -> str:
    """
    Compute hash of dataset for reproducibility tracking.
    
    Args:
        X: Feature array
        y: Target array
        
    Returns:
        Hash string
    """
    # Combine X and y into single array for hashing
    data_combined = np.concatenate([X.flatten(), y.flatten()])
    data_bytes = data_combined.tobytes()
    
    hash_obj = hashlib.md5(data_bytes)
    return hash_obj.hexdigest()[:16]  # First 16 characters


def get_git_commit_hash() -> str:
    """
    Get current git commit hash for experiment tracking.
    
    Returns:
        Git commit hash or 'unknown' if not in git repo
    """
    try:
        import subprocess
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True,
            text=True,
            cwd=os.path.dirname(__file__)
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    
    return 'unknown'


def create_run_name(model_name: str, search_type: str) -> str:
    """
    Create standardized MLflow run name.
    
    Args:
        model_name: Name of the model
        search_type: Type of hyperparameter search
        
    Returns:
        Formatted run name
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    git_hash = get_git_commit_hash()
    return f"{model_name}_{search_type}_{timestamp}_{git_hash}"


def setup_mlflow(experiment_name: str, tracking_uri: Optional[str] = None) -> str:
    """
    Setup MLflow experiment and return experiment ID.
    
    Args:
        experiment_name: Name of the MLflow experiment
        tracking_uri: MLflow tracking URI (defaults to local filesystem)
        
    Returns:
        Experiment ID
    """
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    
    # Create or get experiment
    try:
        experiment_id = mlflow.create_experiment(experiment_name)
    except mlflow.exceptions.MlflowException:
        # Experiment already exists
        experiment = mlflow.get_experiment_by_name(experiment_name)
        experiment_id = experiment.experiment_id
    
    mlflow.set_experiment(experiment_name)
    logger.info(f"Setup MLflow experiment: {experiment_name} (ID: {experiment_id})")
    return experiment_id


def log_mlflow_run(run_name: str, 
                  params: Dict[str, Any], 
                  metrics: Dict[str, float],
                  artifacts: List[str],
                  model: Optional[Any] = None,
                  tags: Optional[Dict[str, str]] = None) -> str:
    """
    Log complete MLflow run with parameters, metrics, and artifacts.
    
    Args:
        run_name: Name for the run
        params: Parameters to log
        metrics: Metrics to log
        artifacts: List of artifact file paths to log
        model: Model to log (optional)
        tags: Additional tags (optional)
        
    Returns:
        MLflow run ID
    """
    with mlflow.start_run(run_name=run_name) as run:
        # Log parameters
        for key, value in params.items():
            if isinstance(value, dict):
                # Flatten nested dictionaries
                for nested_key, nested_value in value.items():
                    mlflow.log_param(f"{key}.{nested_key}", nested_value)
            else:
                mlflow.log_param(key, value)
        
        # Log metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float, np.number)):
                mlflow.log_metric(key, float(value))
            elif isinstance(value, dict):
                # Log nested metrics
                for nested_key, nested_value in value.items():
                    if isinstance(nested_value, (int, float, np.number)):
                        mlflow.log_metric(f"{key}.{nested_key}", float(nested_value))
        
        # Log artifacts
        for artifact_path in artifacts:
            if os.path.exists(artifact_path):
                if os.path.isfile(artifact_path):
                    mlflow.log_artifact(artifact_path)
                else:
                    mlflow.log_artifacts(artifact_path)
            else:
                logger.warning(f"Artifact not found: {artifact_path}")
        
        # Log model
        if model is not None:
            try:
                mlflow.sklearn.log_model(model, "model")
            except Exception as e:
                logger.warning(f"Failed to log model: {e}")
        
        # Log tags
        if tags:
            mlflow.set_tags(tags)
        
        # Log additional metadata
        mlflow.set_tag("git_commit", get_git_commit_hash())
        mlflow.set_tag("timestamp", datetime.now().isoformat())
        
        run_id = run.info.run_id
        logger.info(f"Logged MLflow run: {run_name} (ID: {run_id})")
        
    return run_id


def save_model_metadata(model: Any, 
                       feature_mode: str,
                       model_params: Dict[str, Any],
                       metrics: Dict[str, float],
                       data_hash: str,
                       path: str) -> str:
    """
    Save model metadata as JSON file.
    
    Args:
        model: Trained model
        feature_mode: Feature extraction mode used
        model_params: Model parameters
        metrics: Performance metrics
        data_hash: Hash of training data
        path: Path to save metadata
        
    Returns:
        Path where metadata was saved
    """
    metadata = {
        'model_class': model.__class__.__name__,
        'feature_mode': feature_mode,
        'model_params': model_params,
        'metrics': metrics,
        'data_hash': data_hash,
        'git_commit': get_git_commit_hash(),
        'timestamp': datetime.now().isoformat(),
        'sklearn_version': None,
        'python_version': None
    }
    
    # Add version information
    try:
        import sklearn
        metadata['sklearn_version'] = sklearn.__version__
    except ImportError:
        pass
    
    try:
        import sys
        metadata['python_version'] = sys.version
    except ImportError:
        pass
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    with open(path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    
    logger.info(f"Saved model metadata to {path}")
    return path


def load_model_metadata(path: str) -> Dict[str, Any]:
    """
    Load model metadata from JSON file.
    
    Args:
        path: Path to metadata file
        
    Returns:
        Metadata dictionary
    """
    with open(path, 'r') as f:
        metadata = json.load(f)
    
    logger.info(f"Loaded model metadata from {path}")
    return metadata


class ModelRegistry:
    """Simple model registry for tracking best models."""
    
    def __init__(self, registry_path: str = "artifacts/model_registry.json"):
        self.registry_path = registry_path
        self.registry = self._load_registry()
    
    def _load_registry(self) -> Dict[str, Any]:
        """Load registry from disk."""
        if os.path.exists(self.registry_path):
            with open(self.registry_path, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_registry(self) -> None:
        """Save registry to disk."""
        os.makedirs(os.path.dirname(self.registry_path), exist_ok=True)
        with open(self.registry_path, 'w') as f:
            json.dump(self.registry, f, indent=2, default=str)
    
    def register_model(self, 
                      model_name: str,
                      feature_mode: str,
                      metric_value: float,
                      metric_name: str = 'accuracy',
                      model_path: str = None,
                      metadata: Dict[str, Any] = None) -> bool:
        """
        Register a model if it's better than current best.
        
        Args:
            model_name: Name of the model
            feature_mode: Feature extraction mode
            metric_value: Primary metric value
            metric_name: Name of the primary metric
            model_path: Path to saved model
            metadata: Additional metadata
            
        Returns:
            True if model was registered (is new best), False otherwise
        """
        key = f"{model_name}_{feature_mode}"
        
        # Check if this is the best model for this combination
        if key not in self.registry or metric_value > self.registry[key].get(metric_name, -np.inf):
            self.registry[key] = {
                'model_name': model_name,
                'feature_mode': feature_mode,
                metric_name: metric_value,
                'model_path': model_path,
                'registered_at': datetime.now().isoformat(),
                'metadata': metadata or {}
            }
            self._save_registry()
            logger.info(f"Registered new best model: {key} ({metric_name}={metric_value:.4f})")
            return True
        
        logger.info(f"Model not registered (not better): {key} ({metric_name}={metric_value:.4f})")
        return False
    
    def get_best_model(self, model_name: str = None, feature_mode: str = None) -> Optional[Dict[str, Any]]:
        """
        Get best model information.
        
        Args:
            model_name: Filter by model name (optional)
            feature_mode: Filter by feature mode (optional)
            
        Returns:
            Best model info or None
        """
        candidates = []
        
        for key, info in self.registry.items():
            if model_name and info['model_name'] != model_name:
                continue
            if feature_mode and info['feature_mode'] != feature_mode:
                continue
            candidates.append(info)
        
        if not candidates:
            return None
        
        # Return model with highest accuracy (or first metric found)
        metric_keys = ['accuracy', 'f1_macro', 'f1_score']
        for metric_key in metric_keys:
            best = max(candidates, key=lambda x: x.get(metric_key, -np.inf))
            if best.get(metric_key, -np.inf) > -np.inf:
                return best
        
        return candidates[0]  # Fallback to first candidate


def ensure_dir(path: str) -> str:
    """
    Ensure directory exists, create if not.
    
    Args:
        path: Directory path
        
    Returns:
        The path that was ensured
    """
    os.makedirs(path, exist_ok=True)
    return path


def safe_filename(name: str) -> str:
    """
    Convert string to safe filename.
    
    Args:
        name: String to convert
        
    Returns:
        Safe filename string
    """
    # Replace problematic characters
    safe_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_"
    return ''.join(c if c in safe_chars else '_' for c in name)


if __name__ == "__main__":
    # Test the module
    print("Testing utils.py...")
    
    # Test seed setting
    set_seed(42)
    print(f"Random number after seed: {np.random.random()}")
    
    # Test data hash
    X = np.random.random((100, 784))
    y = np.random.randint(0, 10, 100)
    data_hash = compute_data_hash(X, y)
    print(f"Data hash: {data_hash}")
    
    # Test run name creation
    run_name = create_run_name("test_model", "grid")
    print(f"Run name: {run_name}")
    
    # Test model registry
    registry = ModelRegistry("test_registry.json")
    registered = registry.register_model("test_model", "pixels", 0.95, "accuracy")
    print(f"Model registered: {registered}")
    
    best = registry.get_best_model()
    print(f"Best model: {best}")
    
    # Clean up
    if os.path.exists("test_registry.json"):
        os.remove("test_registry.json")
    
    print("utils.py test completed!")