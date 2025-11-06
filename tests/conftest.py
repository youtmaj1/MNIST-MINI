"""
Test configuration and setup for pytest.
"""

import os
import sys
import pytest
import tempfile
import shutil
from unittest.mock import patch

# Add src to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

@pytest.fixture(autouse=True)
def setup_test_environment():
    """Set up test environment for all tests."""
    # Create temporary directories for artifacts
    temp_dir = tempfile.mkdtemp()
    
    # Set environment variables
    os.environ['ARTIFACTS_DIR'] = temp_dir
    os.environ['MLFLOW_TRACKING_URI'] = f'file://{temp_dir}/mlruns'
    
    # Create necessary subdirectories
    os.makedirs(os.path.join(temp_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(temp_dir, 'plots'), exist_ok=True)
    os.makedirs(os.path.join(temp_dir, 'mlruns'), exist_ok=True)
    
    yield temp_dir
    
    # Cleanup
    try:
        shutil.rmtree(temp_dir)
    except Exception:
        pass  # Ignore cleanup errors

@pytest.fixture
def sample_mnist_data():
    """Provide sample MNIST-like data for testing."""
    import numpy as np
    
    # Create synthetic MNIST-like data
    X = np.random.randint(0, 255, (100, 28, 28)).astype(np.float32)
    y = np.random.randint(0, 10, 100)
    
    return X, y

@pytest.fixture
def mock_mlflow():
    """Mock MLflow functionality."""
    with patch('mlflow.start_run'), \
         patch('mlflow.log_param'), \
         patch('mlflow.log_metric'), \
         patch('mlflow.log_artifact'), \
         patch('mlflow.set_experiment'), \
         patch('mlflow.create_experiment'):
        yield

# Configure matplotlib for headless testing
import matplotlib
matplotlib.use('Agg')

# Suppress warnings during testing
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)