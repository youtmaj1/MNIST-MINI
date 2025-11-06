"""
Tests for API endpoints using FastAPI test client.
Tests the serving functionality without requiring a running server.
"""

import pytest
import numpy as np
import base64
import json
import tempfile
import os
from io import BytesIO
from PIL import Image
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient
from src.serve import app, load_model, preprocess_image, predict_single


class TestPreprocessing:
    """Test image preprocessing functionality."""
    
    def test_preprocess_base64_image(self):
        """Test preprocessing base64 encoded image."""
        # Create a simple 28x28 test image
        img = Image.new('L', (28, 28), color=128)
        
        # Convert to base64
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Preprocess
        img_array = preprocess_image(img_b64)
        
        assert img_array.shape == (28, 28)
        assert img_array.dtype == np.float32
    
    def test_preprocess_data_url(self):
        """Test preprocessing image with data URL prefix."""
        # Create test image
        img = Image.new('L', (28, 28), color=128)
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Add data URL prefix
        data_url = f"data:image/png;base64,{img_b64}"
        
        # Preprocess
        img_array = preprocess_image(data_url)
        
        assert img_array.shape == (28, 28)
    
    def test_preprocess_pil_image(self):
        """Test preprocessing PIL Image directly."""
        img = Image.new('L', (28, 28), color=128)
        
        img_array = preprocess_image(img)
        
        assert img_array.shape == (28, 28)
        assert img_array.dtype == np.float32
    
    def test_preprocess_resize_image(self):
        """Test that images are resized to 28x28."""
        # Create larger image
        img = Image.new('L', (56, 56), color=128)
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        img_array = preprocess_image(img_b64)
        
        assert img_array.shape == (28, 28)
    
    def test_preprocess_convert_grayscale(self):
        """Test that RGB images are converted to grayscale."""
        # Create RGB image
        img = Image.new('RGB', (28, 28), color=(128, 128, 128))
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        img_array = preprocess_image(img_b64)
        
        assert img_array.shape == (28, 28)
    
    def test_preprocess_invalid_base64(self):
        """Test error handling for invalid base64."""
        with pytest.raises(Exception):  # Should raise HTTPException, but we'll catch any exception
            preprocess_image("invalid_base64_data")


class TestPrediction:
    """Test prediction functionality."""
    
    @patch('src.serve.MODEL_PIPELINE')
    def test_predict_single(self, mock_pipeline):
        """Test single image prediction."""
        # Mock model pipeline
        mock_pipeline.predict.return_value = np.array([5])
        mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.4, 0.1, 0.0, 0.0, 0.0]])
        
        # Test image
        image = np.random.random((28, 28)).astype(np.float32)
        
        # Make prediction
        result = predict_single(image, top_k=3)
        
        assert 'label' in result
        assert 'probabilities' in result
        assert 'top_k' in result
        assert 'processing_time_ms' in result
        
        assert result['label'] == 5
        assert len(result['probabilities']) == 10
        assert len(result['top_k']) == 3
        assert result['processing_time_ms'] > 0


class TestAPIEndpoints:
    """Test API endpoints using TestClient."""
    
    def setUp(self):
        """Set up test client."""
        self.client = TestClient(app)
    
    def test_health_endpoint(self):
        """Test health check endpoint."""
        response = self.client.get("/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "status" in data
        assert "model_loaded" in data
        assert "model_version" in data
        assert "timestamp" in data
    
    def test_model_info_endpoint_no_model(self):
        """Test model info endpoint when no model is loaded."""
        response = self.client.get("/model/info")
        
        # Should return 503 when no model is loaded
        assert response.status_code == 503
    
    def test_stats_endpoint(self):
        """Test stats endpoint."""
        response = self.client.get("/stats")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "total_requests" in data
        assert "endpoints" in data
    
    @patch('src.serve.MODEL_PIPELINE')
    def test_predict_endpoint(self, mock_pipeline):
        """Test predict endpoint."""
        # Mock model pipeline
        mock_pipeline.predict.return_value = np.array([7])
        mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.0, 0.0]])
        
        # Create test image
        img = Image.new('L', (28, 28), color=128)
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Make request
        response = self.client.post(
            "/predict",
            json={"image_data": img_b64}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "request_id" in data
        assert "label" in data
        assert "probabilities" in data
        assert "top_k" in data
        assert "model_version" in data
        assert "processing_time_ms" in data
        
        assert data["label"] == 7
        assert len(data["probabilities"]) == 10
        assert len(data["top_k"]) == 3
    
    @patch('src.serve.MODEL_PIPELINE')
    def test_predict_batch_endpoint(self, mock_pipeline):
        """Test batch predict endpoint."""
        # Mock model pipeline
        mock_pipeline.predict.return_value = np.array([3])
        mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.1, 0.1, 0.5, 0.1, 0.1, 0.1, 0.0, 0.0, 0.0]])
        
        # Create test images
        images = []
        for _ in range(3):
            img = Image.new('L', (28, 28), color=128)
            buffer = BytesIO()
            img.save(buffer, format='PNG')
            img_b64 = base64.b64encode(buffer.getvalue()).decode()
            images.append(img_b64)
        
        # Make request
        response = self.client.post(
            "/predict_batch",
            json={"images": images}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "request_id" in data
        assert "predictions" in data
        assert "total_processing_time_ms" in data
        
        assert len(data["predictions"]) == 3
        
        # Check individual predictions
        for pred in data["predictions"]:
            assert "label" in pred
            assert "probabilities" in pred
            assert "top_k" in pred
    
    def test_predict_batch_size_limit(self):
        """Test batch size limit."""
        # Create too many images
        images = ["fake_image_data"] * 101
        
        response = self.client.post(
            "/predict_batch",
            json={"images": images}
        )
        
        assert response.status_code == 400
        assert "too large" in response.json()["detail"].lower()
    
    @patch('src.serve.MODEL_PIPELINE')
    def test_predict_file_endpoint(self, mock_pipeline):
        """Test file upload prediction endpoint."""
        # Mock model pipeline
        mock_pipeline.predict.return_value = np.array([2])
        mock_pipeline.predict_proba.return_value = np.array([[0.1, 0.1, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.0]])
        
        # Create test image file
        img = Image.new('L', (28, 28), color=128)
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        buffer.seek(0)
        
        # Make request
        response = self.client.post(
            "/predict_file",
            files={"file": ("test.png", buffer, "image/png")}
        )
        
        assert response.status_code == 200
        data = response.json()
        
        assert "request_id" in data
        assert "label" in data
        assert data["label"] == 2
    
    def test_predict_file_invalid_type(self):
        """Test file upload with invalid file type."""
        # Create text file
        text_content = BytesIO(b"This is not an image")
        
        response = self.client.post(
            "/predict_file",
            files={"file": ("test.txt", text_content, "text/plain")}
        )
        
        assert response.status_code == 400
        assert "must be an image" in response.json()["detail"].lower()
    
    @patch('src.serve.load_model')
    def test_reload_model_endpoint(self, mock_load_model):
        """Test model reload endpoint."""
        mock_load_model.return_value = None
        
        response = self.client.post("/model/reload")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "message" in data
        assert "reloaded successfully" in data["message"].lower()


class TestModelLoading:
    """Test model loading functionality."""
    
    def test_load_model_nonexistent_file(self):
        """Test error handling for nonexistent model file."""
        with pytest.raises(FileNotFoundError):
            load_model("nonexistent_model.joblib")
    
    @patch('src.utils.load_pipeline')
    def test_load_model_success(self, mock_load_pipeline):
        """Test successful model loading."""
        # Mock pipeline
        mock_pipeline = MagicMock()
        mock_load_pipeline.return_value = mock_pipeline
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.joblib') as tmp:
            load_model(tmp.name)
            
            # Check that global variables are set
            from src.serve import MODEL_PIPELINE
            assert MODEL_PIPELINE is not None


class TestIntegration:
    """Integration tests for API functionality."""
    
    @patch('src.serve.MODEL_PIPELINE')
    def test_full_prediction_workflow(self, mock_pipeline):
        """Test complete prediction workflow."""
        # Mock a complete pipeline
        mock_pipeline.predict.return_value = np.array([8])
        mock_pipeline.predict_proba.return_value = np.array([[0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.6, 0.0]])
        
        client = TestClient(app)
        
        # Create realistic test image (digit-like)
        img = Image.new('L', (28, 28), color=255)  # White background
        # Draw simple vertical lines (like digit 1)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(img)
        draw.rectangle([12, 5, 16, 25], fill=0)  # Black vertical line
        
        buffer = BytesIO()
        img.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Test single prediction
        response = client.post("/predict", json={"image_data": img_b64})
        assert response.status_code == 200
        
        data = response.json()
        assert data["label"] == 8
        assert len(data["top_k"]) == 3
        
        # Test that top prediction has highest probability
        top_pred = data["top_k"][0]
        assert top_pred["label"] == 8
        assert top_pred["probability"] > 0.5


if __name__ == "__main__":
    pytest.main([__file__])