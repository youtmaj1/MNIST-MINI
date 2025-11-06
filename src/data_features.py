"""
Data loading, preprocessing, and feature extraction for MNIST dataset.
Supports multiple feature extraction modes: pixels, PCA, HOG, and CNN embeddings.
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict, Any
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from skimage.feature import hog
from skimage.transform import rotate
import tensorflow as tf
from tensorflow import keras
import joblib
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SEED = 42


def load_mnist(path: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load MNIST dataset from local npz file or Keras fallback.
    
    Args:
        path: Path to local mnist.npz file. If None, loads from Keras.
        
    Returns:
        Tuple of (X, y) where X is images (N, 28, 28) and y is labels (N,)
    """
    if path and os.path.exists(path):
        logger.info(f"Loading MNIST from local file: {path}")
        data = np.load(path)
        X = np.concatenate([data['x_train'], data['x_test']])
        y = np.concatenate([data['y_train'], data['y_test']])
    else:
        logger.info("Loading MNIST from Keras datasets")
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
        X = np.concatenate([x_train, x_test])
        y = np.concatenate([y_train, y_test])
        
        # Save for future use
        data_dir = os.path.dirname(path) if path else 'data'
        os.makedirs(data_dir, exist_ok=True)
        save_path = path or os.path.join(data_dir, 'mnist.npz')
        np.savez_compressed(save_path, x_train=x_train, y_train=y_train, 
                          x_test=x_test, y_test=y_test)
        logger.info(f"Saved MNIST to {save_path}")
    
    logger.info(f"Loaded MNIST: X shape {X.shape}, y shape {y.shape}")
    return X.astype(np.float32), y.astype(np.int32)


def train_val_test_split(X: np.ndarray, y: np.ndarray, 
                        test_size: float = 0.1, 
                        val_size: float = 0.1, 
                        seed: int = SEED) -> Tuple[np.ndarray, ...]:
    """
    Split data into train/validation/test sets.
    
    Args:
        X: Input features
        y: Target labels
        test_size: Fraction for test set
        val_size: Fraction for validation set (from remaining after test split)
        seed: Random seed
        
    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
    """
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=seed, stratify=y_temp
    )
    
    logger.info(f"Data split - Train: {X_train.shape[0]}, Val: {X_val.shape[0]}, Test: {X_test.shape[0]}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_features(X: np.ndarray, mode: str = 'pixels', **kwargs) -> np.ndarray:
    """
    Build features from raw MNIST images.
    
    Args:
        X: Input images (N, 28, 28) or (N, 784) if already flattened
        mode: Feature extraction mode - 'pixels', 'pca', 'hog', 'embed'
        **kwargs: Additional parameters for each mode
        
    Returns:
        Extracted features as numpy array
    """
    # Ensure input is in correct format
    if X.ndim == 3:
        X_reshaped = X.reshape(X.shape[0], -1)  # Flatten to (N, 784)
        X_images = X  # Keep original shape for HOG/CNN
    else:
        X_reshaped = X
        X_images = X.reshape(X.shape[0], 28, 28)
    
    if mode == 'pixels':
        return _build_pixel_features(X_reshaped, **kwargs)
    elif mode == 'pca':
        return _build_pca_features(X_reshaped, **kwargs)
    elif mode == 'hog':
        return _build_hog_features(X_images, **kwargs)
    elif mode == 'embed':
        return _build_embedding_features(X_images, **kwargs)
    else:
        raise ValueError(f"Unknown feature mode: {mode}")


def _build_pixel_features(X: np.ndarray, normalize: str = 'minmax') -> np.ndarray:
    """Build simple pixel features with normalization."""
    X_feat = X.copy()
    
    if normalize == 'minmax':
        X_feat = X_feat / 255.0  # Scale to [0, 1]
    elif normalize == 'standard':
        scaler = StandardScaler()
        X_feat = scaler.fit_transform(X_feat)
    elif normalize == 'none':
        pass
    else:
        raise ValueError(f"Unknown normalization: {normalize}")
    
    logger.info(f"Built pixel features: {X_feat.shape}, normalize={normalize}")
    return X_feat.astype(np.float32)


def _build_pca_features(X: np.ndarray, n_components: int = 64, 
                       normalize: str = 'standard') -> np.ndarray:
    """Build PCA features."""
    # Normalize first
    if normalize == 'standard':
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X / 255.0)
    else:
        X_scaled = X / 255.0
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)
    
    logger.info(f"Built PCA features: {X_pca.shape}, explained_variance_ratio sum: {pca.explained_variance_ratio_.sum():.3f}")
    return X_pca.astype(np.float32)


def _build_hog_features(X: np.ndarray, orientations: int = 9, 
                       pixels_per_cell: Tuple[int, int] = (7, 7),
                       cells_per_block: Tuple[int, int] = (2, 2)) -> np.ndarray:
    """Build HOG (Histogram of Oriented Gradients) features."""
    features = []
    
    for i, img in enumerate(X):
        if i % 1000 == 0:
            logger.info(f"Processing HOG features: {i}/{len(X)}")
            
        # Normalize image
        img_norm = img / 255.0
        
        # Extract HOG features
        hog_feat = hog(img_norm, 
                      orientations=orientations,
                      pixels_per_cell=pixels_per_cell,
                      cells_per_block=cells_per_block,
                      block_norm='L2-Hys',
                      feature_vector=True)
        features.append(hog_feat)
    
    X_hog = np.array(features)
    logger.info(f"Built HOG features: {X_hog.shape}")
    return X_hog.astype(np.float32)


def _build_embedding_features(X: np.ndarray, embed_dim: int = 64, 
                             cache_path: Optional[str] = None) -> np.ndarray:
    """Build CNN embedding features."""
    if cache_path and os.path.exists(cache_path):
        logger.info(f"Loading cached embeddings from {cache_path}")
        return np.load(cache_path)
    
    logger.info("Training CNN for embeddings...")
    
    # Prepare data
    X_norm = X[..., np.newaxis] / 255.0  # Add channel dimension and normalize
    
    # Simple CNN encoder
    model = keras.Sequential([
        keras.layers.Conv2D(32, 3, activation='relu', input_shape=(28, 28, 1)),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, activation='relu'),
        keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, activation='relu'),
        keras.layers.GlobalAveragePooling2D(),
        keras.layers.Dense(embed_dim, activation='relu'),
        keras.layers.Dense(10, activation='softmax')  # Classification head for training
    ])
    
    # Quick training to learn meaningful representations
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    
    # Create dummy labels for unsupervised-like training (use image indices % 10)
    dummy_labels = np.arange(len(X)) % 10
    
    # Train briefly
    model.fit(X_norm, dummy_labels, epochs=3, batch_size=256, verbose=1, validation_split=0.1)
    
    # Extract embeddings (remove classification head)
    encoder = keras.Model(inputs=model.input, outputs=model.layers[-2].output)
    embeddings = encoder.predict(X_norm, batch_size=256, verbose=1)
    
    # Cache embeddings
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        np.save(cache_path, embeddings)
        logger.info(f"Cached embeddings to {cache_path}")
    
    logger.info(f"Built CNN embeddings: {embeddings.shape}")
    return embeddings.astype(np.float32)


def augment_batch(X_batch: np.ndarray, y_batch: np.ndarray, 
                 aug_cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply data augmentation to a batch of images.
    
    Args:
        X_batch: Batch of images (N, 28, 28)
        y_batch: Batch of labels (N,)
        aug_cfg: Augmentation configuration dict
        
    Returns:
        Augmented (X_batch, y_batch)
    """
    if not aug_cfg.get('enabled', False):
        return X_batch, y_batch
    
    X_aug = []
    y_aug = []
    
    rotation_range = aug_cfg.get('rotation_degrees', 10)
    translation_range = aug_cfg.get('translation_pixels', 2)
    
    for img, label in zip(X_batch, y_batch):
        # Original image
        X_aug.append(img)
        y_aug.append(label)
        
        # Rotated version
        if rotation_range > 0:
            angle = np.random.uniform(-rotation_range, rotation_range)
            img_rot = rotate(img, angle, mode='constant', cval=0, preserve_range=True)
            X_aug.append(img_rot)
            y_aug.append(label)
        
        # Translated version (simple shift)
        if translation_range > 0:
            shift_x = np.random.randint(-translation_range, translation_range + 1)
            shift_y = np.random.randint(-translation_range, translation_range + 1)
            img_trans = np.roll(img, shift_x, axis=1)
            img_trans = np.roll(img_trans, shift_y, axis=0)
            X_aug.append(img_trans)
            y_aug.append(label)
    
    return np.array(X_aug), np.array(y_aug)


def create_feature_pipeline(mode: str, **kwargs):
    """
    Create a feature transformation pipeline that can be saved and reused.
    
    Args:
        mode: Feature extraction mode
        **kwargs: Parameters for the feature extraction
        
    Returns:
        Pipeline object that can transform new data
    """
    from sklearn.pipeline import Pipeline
    from sklearn.base import BaseEstimator, TransformerMixin
    
    class FeatureTransformer(BaseEstimator, TransformerMixin):
        def __init__(self, mode, **params):
            self.mode = mode
            self.params = params
            self.fitted_components = {}
        
        def fit(self, X, y=None):
            if self.mode == 'pca':
                # Fit PCA and scaler
                X_reshaped = X.reshape(X.shape[0], -1) if X.ndim == 3 else X
                if self.params.get('normalize', 'standard') == 'standard':
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X_reshaped / 255.0)
                    self.fitted_components['scaler'] = scaler
                else:
                    X_scaled = X_reshaped / 255.0
                
                pca = PCA(n_components=self.params.get('n_components', 64), random_state=SEED)
                pca.fit(X_scaled)
                self.fitted_components['pca'] = pca
            
            return self
        
        def transform(self, X):
            return build_features(X, mode=self.mode, 
                                fitted_components=getattr(self, 'fitted_components', {}),
                                **self.params)
    
    return FeatureTransformer(mode, **kwargs)


if __name__ == "__main__":
    # Test the module
    print("Testing data_features.py...")
    
    # Load data
    X, y = load_mnist()
    print(f"Loaded data: X {X.shape}, y {y.shape}")
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(X, y)
    
    # Test different feature modes
    modes = ['pixels', 'pca', 'hog']
    for mode in modes:
        print(f"\nTesting {mode} features...")
        X_feat = build_features(X_train[:100], mode=mode)  # Test on small subset
        print(f"{mode} features shape: {X_feat.shape}")