"""
Smoke tests for data loading and preprocessing functionality.
Tests basic functionality without heavy computation.
"""

import pytest
import numpy as np
import os
import tempfile
from unittest.mock import patch, MagicMock

from src.data_features import (
    load_mnist, train_val_test_split, build_features,
    augment_batch, create_feature_pipeline
)


class TestDataLoading:
    """Test data loading functionality."""
    
    def test_load_mnist_from_keras(self):
        """Test loading MNIST from Keras when no local file exists."""
        with patch('tensorflow.keras.datasets.mnist.load_data') as mock_load:
            # Mock Keras data
            mock_load.return_value = (
                (np.random.randint(0, 255, (100, 28, 28)), np.random.randint(0, 10, 100)),
                (np.random.randint(0, 255, (20, 28, 28)), np.random.randint(0, 10, 20))
            )
            
            X, y = load_mnist()
            
            assert X.shape == (120, 28, 28)
            assert y.shape == (120,)
            assert X.dtype == np.float32
            assert y.dtype == np.int32
    
    def test_load_mnist_from_file(self):
        """Test loading MNIST from existing npz file."""
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as tmp:
            # Create mock data
            X_train = np.random.randint(0, 255, (100, 28, 28))
            y_train = np.random.randint(0, 10, 100)
            X_test = np.random.randint(0, 255, (20, 28, 28))
            y_test = np.random.randint(0, 10, 20)
            
            np.savez_compressed(tmp.name, 
                              x_train=X_train, y_train=y_train,
                              x_test=X_test, y_test=y_test)
            
            X, y = load_mnist(tmp.name)
            
            assert X.shape == (120, 28, 28)
            assert y.shape == (120,)
        
        # Clean up
        os.unlink(tmp.name)


class TestDataSplitting:
    """Test data splitting functionality."""
    
    def test_train_val_test_split(self):
        """Test train/validation/test split."""
        # Create dummy data
        X = np.random.random((1000, 784))
        y = np.random.randint(0, 10, 1000)
        
        X_train, X_val, X_test, y_train, y_val, y_test = train_val_test_split(
            X, y, test_size=0.1, val_size=0.1, seed=42
        )
        
        # Check shapes
        assert X_train.shape[0] + X_val.shape[0] + X_test.shape[0] == 1000
        assert y_train.shape[0] + y_val.shape[0] + y_test.shape[0] == 1000
        
        # Check approximate sizes (allowing for rounding)
        assert 80 <= X_test.shape[0] <= 120  # ~10%
        assert 80 <= X_val.shape[0] <= 120   # ~10%
        assert 700 <= X_train.shape[0] <= 900  # ~80%
    
    def test_split_reproducibility(self):
        """Test that splits are reproducible with same seed."""
        X = np.random.random((100, 784))
        y = np.random.randint(0, 10, 100)
        
        split1 = train_val_test_split(X, y, seed=42)
        split2 = train_val_test_split(X, y, seed=42)
        
        # Check that splits are identical
        for s1, s2 in zip(split1, split2):
            np.testing.assert_array_equal(s1, s2)


class TestFeatureExtraction:
    """Test feature extraction functionality."""
    
    def setUp(self):
        """Set up test data."""
        self.X_3d = np.random.randint(0, 255, (50, 28, 28)).astype(np.float32)
        self.X_2d = self.X_3d.reshape(50, -1)
    
    def test_pixel_features(self):
        """Test pixel feature extraction."""
        X_feat = build_features(self.X_3d, mode='pixels')
        
        assert X_feat.shape == (50, 784)
        assert X_feat.dtype == np.float32
        assert 0 <= X_feat.max() <= 1  # Should be normalized
    
    def test_pixel_features_normalization(self):
        """Test different normalization modes for pixels."""
        X_minmax = build_features(self.X_3d, mode='pixels', normalize='minmax')
        X_standard = build_features(self.X_3d, mode='pixels', normalize='standard')
        X_none = build_features(self.X_3d, mode='pixels', normalize='none')
        
        assert 0 <= X_minmax.max() <= 1
        assert X_standard.mean() == pytest.approx(0, abs=1e-10)
        assert X_none.max() > 1  # Should be unnormalized
    
    def test_pca_features(self):
        """Test PCA feature extraction."""
        X_feat = build_features(self.X_3d, mode='pca', n_components=32)
        
        assert X_feat.shape == (50, 32)
        assert X_feat.dtype == np.float32
    
    @patch('skimage.feature.hog')
    def test_hog_features(self, mock_hog):
        """Test HOG feature extraction."""
        # Mock HOG to return fixed size features
        mock_hog.return_value = np.random.random(100)
        
        X_feat = build_features(self.X_3d, mode='hog')
        
        assert X_feat.shape == (50, 100)
        assert X_feat.dtype == np.float32
        assert mock_hog.call_count == 50  # Should be called for each image
    
    @patch('tensorflow.keras.datasets.mnist.load_data')
    @patch('tensorflow.keras.Sequential')
    def test_embedding_features(self, mock_model_class, mock_load_data):
        """Test CNN embedding feature extraction."""
        # Mock model and its methods
        mock_model = MagicMock()
        mock_model.fit.return_value = None
        mock_model.predict.return_value = np.random.random((50, 64))
        mock_model_class.return_value = mock_model
        
        # Mock encoder model
        mock_encoder = MagicMock()
        mock_encoder.predict.return_value = np.random.random((50, 64))
        
        with patch('tensorflow.keras.Model', return_value=mock_encoder):
            X_feat = build_features(self.X_3d, mode='embed', embed_dim=64)
        
        assert X_feat.shape == (50, 64)
        assert X_feat.dtype == np.float32
    
    def test_invalid_mode(self):
        """Test that invalid mode raises error."""
        with pytest.raises(ValueError, match="Unknown feature mode"):
            build_features(self.X_3d, mode='invalid_mode')


class TestDataAugmentation:
    """Test data augmentation functionality."""
    
    def test_augmentation_disabled(self):
        """Test that augmentation does nothing when disabled."""
        X = np.random.randint(0, 255, (10, 28, 28))
        y = np.random.randint(0, 10, 10)
        
        X_aug, y_aug = augment_batch(X, y, {'enabled': False})
        
        np.testing.assert_array_equal(X_aug, X)
        np.testing.assert_array_equal(y_aug, y)
    
    def test_augmentation_enabled(self):
        """Test that augmentation increases data size."""
        X = np.random.randint(0, 255, (5, 28, 28))
        y = np.random.randint(0, 10, 5)
        
        aug_cfg = {
            'enabled': True,
            'rotation_degrees': 10,
            'translation_pixels': 2
        }
        
        X_aug, y_aug = augment_batch(X, y, aug_cfg)
        
        # Should have more samples due to augmentation
        assert len(X_aug) > len(X)
        assert len(y_aug) > len(y)
        assert len(X_aug) == len(y_aug)


class TestFeaturePipeline:
    """Test feature pipeline functionality."""
    
    def test_create_feature_pipeline(self):
        """Test creating feature pipeline."""
        pipeline = create_feature_pipeline('pixels', normalize='minmax')
        
        assert hasattr(pipeline, 'fit')
        assert hasattr(pipeline, 'transform')
        assert pipeline.mode == 'pixels'
        assert pipeline.params['normalize'] == 'minmax'
    
    def test_pipeline_fit_transform(self):
        """Test pipeline fit and transform."""
        X = np.random.randint(0, 255, (20, 28, 28))
        
        pipeline = create_feature_pipeline('pixels')
        pipeline.fit(X)
        
        X_transformed = pipeline.transform(X)
        
        assert X_transformed.shape == (20, 784)
        assert X_transformed.dtype == np.float32


if __name__ == "__main__":
    pytest.main([__file__])