"""
Main training orchestrator for MNIST classification.
Coordinates data loading, feature extraction, model training, evaluation, and MLflow logging.
"""

import os
import json
import time
import argparse
from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin

# Local imports
from src.data_features import load_mnist, train_val_test_split, build_features, create_feature_pipeline
from src.models import get_model_factory, train_with_search
from src.eval_viz import evaluate, save_plots_summary, create_model_comparison_table
from src.utils import (
    set_seed, save_pipeline, setup_mlflow, log_mlflow_run, 
    create_run_name, compute_data_hash, ModelRegistry, ensure_dir
)

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SEED = 42


class FeatureTransformer(BaseEstimator, TransformerMixin):
    """Custom transformer for feature extraction pipeline."""
    
    def __init__(self, mode: str = 'pixels', **params):
        self.mode = mode
        self.params = params
    
    def fit(self, X, y=None):
        # Nothing to fit for most modes, but could be extended
        return self
    
    def transform(self, X):
        return build_features(X, mode=self.mode, **self.params)


def run_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run a complete ML experiment.
    
    Args:
        config: Experiment configuration dictionary
        
    Returns:
        Dictionary with experiment results
    """
    logger.info(f"Starting experiment with config: {config}")
    
    # Set seed for reproducibility
    set_seed(config.get('seed', SEED))
    
    # Load and split data
    logger.info("Loading MNIST data...")
    X, y = load_mnist(config.get('data_path'))
    data_hash = compute_data_hash(X, y)
    
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
        X, y, 
        test_size=config.get('test_size', 0.1),
        val_size=config.get('val_size', 0.1),
        seed=config.get('seed', SEED)
    )
    
    # Extract features
    feature_mode = config.get('feature_mode', 'pixels')
    feature_params = config.get('feature_params', {})
    
    logger.info(f"Extracting features using mode: {feature_mode}")
    start_time = time.time()
    
    X_train_feat = build_features(X_train, mode=feature_mode, **feature_params)
    X_val_feat = build_features(X_val, mode=feature_mode, **feature_params)
    X_test_feat = build_features(X_test, mode=feature_mode, **feature_params)
    
    feature_time = time.time() - start_time
    logger.info(f"Feature extraction completed in {feature_time:.2f} seconds")
    logger.info(f"Feature shapes - Train: {X_train_feat.shape}, Val: {X_val_feat.shape}, Test: {X_test_feat.shape}")
    
    # Setup MLflow
    experiment_name = f"mnist/{feature_mode}"
    setup_mlflow(experiment_name, config.get('mlflow_tracking_uri'))
    
    # Initialize model registry
    registry = ModelRegistry()
    
    # Train models
    models_to_run = config.get('models', ['softmax'])
    search_strategy = config.get('search', 'grid')
    
    results = []
    
    for model_name in models_to_run:
        try:
            logger.info(f"Training {model_name} with {search_strategy} search...")
            result = train_single_model(
                model_name=model_name,
                X_train=X_train_feat,
                y_train=y_train,
                X_val=X_val_feat,
                y_val=y_val,
                X_test=X_test_feat,
                y_test=y_test,
                search_strategy=search_strategy,
                feature_mode=feature_mode,
                feature_params=feature_params,
                data_hash=data_hash,
                config=config
            )
            
            # Register model if it's the best
            registry.register_model(
                model_name=model_name,
                feature_mode=feature_mode,
                metric_value=result['metrics']['accuracy'],
                metric_name='accuracy',
                model_path=result.get('model_path'),
                metadata=result
            )
            
            results.append(result)
            
        except Exception as e:
            logger.error(f"Failed to train {model_name}: {e}")
            continue
    
    # Create comparison table
    if results:
        comparison_df = create_model_comparison_table(results)
        comparison_path = ensure_dir('artifacts') + '/model_comparison.csv'
        comparison_df.to_csv(comparison_path, index=False)
        logger.info(f"Saved model comparison to {comparison_path}")
    
    # Summary
    best_result = max(results, key=lambda x: x['metrics']['accuracy']) if results else None
    
    experiment_result = {
        'config': config,
        'data_hash': data_hash,
        'feature_extraction_time': feature_time,
        'results': results,
        'best_result': best_result,
        'comparison_table_path': comparison_path if results else None
    }
    
    logger.info(f"Experiment completed. Best accuracy: {best_result['metrics']['accuracy']:.4f}" if best_result else "No successful results")
    
    return experiment_result


def train_single_model(model_name: str,
                      X_train: np.ndarray, y_train: np.ndarray,
                      X_val: np.ndarray, y_val: np.ndarray,
                      X_test: np.ndarray, y_test: np.ndarray,
                      search_strategy: str,
                      feature_mode: str,
                      feature_params: Dict[str, Any],
                      data_hash: str,
                      config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Train a single model with hyperparameter search.
    
    Args:
        model_name: Name of the model to train
        X_train, y_train: Training data
        X_val, y_val: Validation data
        X_test, y_test: Test data
        search_strategy: Hyperparameter search strategy
        feature_mode: Feature extraction mode
        feature_params: Feature extraction parameters
        data_hash: Hash of the dataset
        config: Full configuration
        
    Returns:
        Dictionary with training results
    """
    start_time = time.time()
    
    # Get model factory
    name, estimator, param_grid = get_model_factory(model_name)
    
    # Modify param_grid based on config
    if config.get('quick_search', False):
        # Reduce parameter grid for quick testing
        param_grid = {k: v[:2] if isinstance(v, list) and len(v) > 2 else v 
                     for k, v in param_grid.items()}
        logger.info("Using reduced parameter grid for quick search")
    
    # Train with search
    search_kwargs = config.get('search_kwargs', {})
    best_estimator, search_results = train_with_search(
        estimator=estimator,
        param_grid=param_grid,
        X=X_train,
        y=y_train,
        search=search_strategy,
        seed=config.get('seed', SEED),
        **search_kwargs
    )
    
    training_time = time.time() - start_time
    
    # Evaluate on validation and test sets
    logger.info("Evaluating model...")
    
    # Validation evaluation
    y_val_pred = best_estimator.predict(X_val)
    y_val_proba = None
    if hasattr(best_estimator, 'predict_proba'):
        try:
            y_val_proba = best_estimator.predict_proba(X_val)
        except:
            pass
    
    val_metrics = evaluate(y_val, y_val_pred, y_val_proba)
    
    # Test evaluation
    y_test_pred = best_estimator.predict(X_test)
    y_test_proba = None
    if hasattr(best_estimator, 'predict_proba'):
        try:
            y_test_proba = best_estimator.predict_proba(X_test)
        except:
            pass
    
    test_metrics = evaluate(y_test, y_test_pred, y_test_proba)
    
    # Create pipeline with feature transformer
    feature_transformer = FeatureTransformer(mode=feature_mode, **feature_params)
    pipeline = Pipeline([
        ('features', feature_transformer),
        ('classifier', best_estimator)
    ])
    
    # Fit pipeline on original training data (for serving)
    logger.info("Fitting complete pipeline for serving...")
    pipeline.fit(X_train.reshape(X_train.shape[0], -1) if X_train.ndim == 3 else X_train, y_train)
    
    # Save pipeline
    pipeline_dir = ensure_dir('artifacts/models')
    pipeline_filename = f"{model_name}_{feature_mode}_pipeline.joblib"
    pipeline_path = os.path.join(pipeline_dir, pipeline_filename)
    save_pipeline(pipeline, pipeline_path)
    
    # Generate plots
    plots_dir = ensure_dir(f'artifacts/plots/{model_name}_{feature_mode}')
    saved_plots = save_plots_summary(
        plots_dir=plots_dir,
        model_name=f"{model_name}_{feature_mode}",
        y_true=y_test,
        y_pred=y_test_pred,
        y_proba=y_test_proba,
        X=X_test
    )
    
    # Prepare logging data
    run_name = create_run_name(model_name, search_strategy)
    
    params = {
        'model_name': model_name,
        'feature_mode': feature_mode,
        'feature_params': feature_params,
        'search_strategy': search_strategy,
        'data_hash': data_hash,
        'training_samples': len(X_train),
        'validation_samples': len(X_val),
        'test_samples': len(X_test),
        'feature_dim': X_train.shape[1] if X_train.ndim == 2 else X_train.shape[1:],
        **search_results['best_params']
    }
    
    metrics = {
        'training_time': training_time,
        'cv_score': search_results['best_score'],
        **{f'val_{k}': v for k, v in val_metrics.items()},
        **{f'test_{k}': v for k, v in test_metrics.items()}
    }
    
    artifacts = [pipeline_path] + saved_plots
    
    # Log to MLflow
    run_id = log_mlflow_run(
        run_name=run_name,
        params=params,
        metrics=metrics,
        artifacts=artifacts,
        model=pipeline,
        tags={
            'model_type': model_name,
            'feature_mode': feature_mode,
            'search_strategy': search_strategy
        }
    )
    
    # Compile results
    result = {
        'model_name': model_name,
        'feature_mode': feature_mode,
        'search_type': search_strategy,
        'training_time': training_time,
        'best_params': search_results['best_params'],
        'cv_results': search_results.get('cv_results'),
        'metrics': {
            'cv_score': search_results['best_score'],
            **val_metrics,
            **test_metrics
        },
        'model_path': pipeline_path,
        'plots_paths': saved_plots,
        'mlflow_run_id': run_id
    }
    
    logger.info(f"Completed training {model_name}. Test accuracy: {test_metrics['accuracy']:.4f}")
    
    return result


def main():
    """Main entry point with CLI support."""
    parser = argparse.ArgumentParser(description='Train MNIST models')
    parser.add_argument('--config', type=str, help='Path to config JSON file')
    parser.add_argument('--models', nargs='+', default=['softmax'], 
                       choices=['softmax', 'svm', 'linear_svm', 'random_forest', 'xgboost', 'lightgbm'],
                       help='Models to train')
    parser.add_argument('--feature-mode', type=str, default='pixels',
                       choices=['pixels', 'pca', 'hog', 'embed'],
                       help='Feature extraction mode')
    parser.add_argument('--search', type=str, default='grid',
                       choices=['grid', 'random', 'optuna'],
                       help='Hyperparameter search strategy')
    parser.add_argument('--quick', action='store_true',
                       help='Quick mode with reduced parameter grids')
    parser.add_argument('--seed', type=int, default=SEED,
                       help='Random seed')
    
    args = parser.parse_args()
    
    # Load config from file if provided
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = json.load(f)
    else:
        config = {}
    
    # Override with CLI arguments
    config.update({
        'models': args.models,
        'feature_mode': args.feature_mode,
        'search': args.search,
        'quick_search': args.quick,
        'seed': args.seed
    })
    
    # Ensure output directories exist
    ensure_dir('artifacts')
    ensure_dir('artifacts/models')
    ensure_dir('artifacts/plots')
    
    # Run experiment
    try:
        result = run_experiment(config)
        
        # Save experiment result
        result_path = f"artifacts/experiment_result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(result_path, 'w') as f:
            # Convert numpy types to JSON serializable
            json_result = json.loads(json.dumps(result, default=str))
            json.dump(json_result, f, indent=2)
        
        logger.info(f"Experiment results saved to {result_path}")
        
        if result['best_result']:
            best = result['best_result']
            print(f"\n{'='*50}")
            print(f"EXPERIMENT COMPLETED SUCCESSFULLY")
            print(f"{'='*50}")
            print(f"Best Model: {best['model_name']} ({best['feature_mode']})")
            print(f"Test Accuracy: {best['metrics']['accuracy']:.4f}")
            print(f"Test F1-Macro: {best['metrics']['f1_macro']:.4f}")
            print(f"Model Path: {best['model_path']}")
            print(f"{'='*50}")
        else:
            print("No successful results obtained.")
            
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == "__main__":
    main()