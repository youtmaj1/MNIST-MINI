"""
FastAPI server for serving MNIST classification models.
Provides endpoints for health checks, single predictions, and batch predictions.
"""

import os
import io
import time
import json
import uuid
from typing import List, Dict, Any, Optional, Union
from datetime import datetime

import numpy as np
from PIL import Image
import joblib

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

from src.utils import load_pipeline, load_model_metadata
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Global variables for model
MODEL_PIPELINE = None
MODEL_METADATA = None
MODEL_VERSION = "unknown"

# Request/response models
class HealthCheck(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
    timestamp: str

class PredictionRequest(BaseModel):
    image_data: str = Field(..., description="Base64 encoded image data")

class PredictionResponse(BaseModel):
    request_id: str
    label: int
    probabilities: List[float]
    top_k: List[Dict[str, Union[int, float]]]
    model_version: str
    processing_time_ms: float

class BatchPredictionRequest(BaseModel):
    images: List[str] = Field(..., description="List of base64 encoded images")

class BatchPredictionResponse(BaseModel):
    request_id: str
    predictions: List[PredictionResponse]
    total_processing_time_ms: float

# Create FastAPI app
app = FastAPI(
    title="MNIST Classification API",
    description="API for MNIST digit classification using trained ML models",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging
REQUEST_LOG = []

def log_request(request_data: Dict[str, Any]) -> None:
    """Log request for monitoring."""
    REQUEST_LOG.append({
        **request_data,
        'timestamp': datetime.now().isoformat()
    })
    
    # Keep only last 1000 requests
    if len(REQUEST_LOG) > 1000:
        REQUEST_LOG.pop(0)


def load_model(model_path: str) -> None:
    """Load the trained model pipeline."""
    global MODEL_PIPELINE, MODEL_METADATA, MODEL_VERSION
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    try:
        MODEL_PIPELINE = load_pipeline(model_path)
        logger.info(f"Loaded model pipeline from {model_path}")
        
        # Try to load metadata
        metadata_path = model_path.replace('.joblib', '_metadata.json')
        if os.path.exists(metadata_path):
            MODEL_METADATA = load_model_metadata(metadata_path)
            MODEL_VERSION = MODEL_METADATA.get('timestamp', 'unknown')
        else:
            MODEL_VERSION = datetime.fromtimestamp(os.path.getmtime(model_path)).isoformat()
            
        logger.info(f"Model version: {MODEL_VERSION}")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise


def preprocess_image(image_data: Union[str, bytes, Image.Image]) -> np.ndarray:
    """
    Preprocess image for model prediction.
    
    Args:
        image_data: Base64 string, bytes, or PIL Image
        
    Returns:
        Preprocessed image array
    """
    if isinstance(image_data, str):
        # Decode base64
        import base64
        if image_data.startswith('data:image'):
            # Remove data URL prefix
            image_data = image_data.split(',')[1]
        
        try:
            image_bytes = base64.b64decode(image_data)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {e}")
    elif isinstance(image_data, bytes):
        image_bytes = image_data
    else:
        # Assume it's already a PIL Image
        image = image_data
        image_bytes = None
    
    if image_bytes:
        try:
            image = Image.open(io.BytesIO(image_bytes))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Cannot open image: {e}")
    
    # Convert to grayscale and resize to 28x28
    image = image.convert('L')
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Ensure correct shape (28, 28)
    if img_array.shape != (28, 28):
        raise HTTPException(status_code=400, detail=f"Expected 28x28 image, got {img_array.shape}")
    
    return img_array


def predict_single(image: np.ndarray, top_k: int = 3) -> Dict[str, Any]:
    """
    Make prediction for a single image.
    
    Args:
        image: Preprocessed image array (28, 28)
        top_k: Number of top predictions to return
        
    Returns:
        Prediction dictionary
    """
    if MODEL_PIPELINE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    start_time = time.time()
    
    try:
        # Reshape for pipeline (expects flattened input)
        image_flat = image.reshape(1, -1)
        
        # Predict
        prediction = MODEL_PIPELINE.predict(image_flat)[0]
        probabilities = MODEL_PIPELINE.predict_proba(image_flat)[0]
        
        processing_time = (time.time() - start_time) * 1000
        
        # Get top-k predictions
        top_indices = np.argsort(probabilities)[::-1][:top_k]
        top_k_results = [
            {"label": int(idx), "probability": float(probabilities[idx])}
            for idx in top_indices
        ]
        
        return {
            "label": int(prediction),
            "probabilities": probabilities.tolist(),
            "top_k": top_k_results,
            "processing_time_ms": processing_time
        }
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.on_event("startup")
async def startup_event():
    """Load model on startup."""
    model_path = os.environ.get('MODEL_PATH', 'artifacts/models/softmax_pixels_pipeline.joblib')
    
    if os.path.exists(model_path):
        try:
            load_model(model_path)
            logger.info("Model loaded successfully on startup")
        except Exception as e:
            logger.error(f"Failed to load model on startup: {e}")
    else:
        logger.warning(f"Model path not found: {model_path}")


@app.get("/health", response_model=HealthCheck)
async def health_check():
    """Health check endpoint."""
    return HealthCheck(
        status="healthy" if MODEL_PIPELINE is not None else "unhealthy",
        model_loaded=MODEL_PIPELINE is not None,
        model_version=MODEL_VERSION,
        timestamp=datetime.now().isoformat()
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    top_k: int = 3
):
    """
    Make prediction for a single image.
    
    Args:
        request: Prediction request with base64 image
        top_k: Number of top predictions to return
        
    Returns:
        Prediction response
    """
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        # Preprocess image
        image = preprocess_image(request.image_data)
        
        # Make prediction
        prediction_result = predict_single(image, top_k)
        
        total_time = (time.time() - start_time) * 1000
        
        response = PredictionResponse(
            request_id=request_id,
            label=prediction_result["label"],
            probabilities=prediction_result["probabilities"],
            top_k=prediction_result["top_k"],
            model_version=MODEL_VERSION,
            processing_time_ms=total_time
        )
        
        # Log request in background
        background_tasks.add_task(
            log_request,
            {
                'request_id': request_id,
                'endpoint': '/predict',
                'processing_time_ms': total_time,
                'prediction': prediction_result["label"],
                'top_probability': max(prediction_result["probabilities"])
            }
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction error for request {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@app.post("/predict_batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    top_k: int = 3
):
    """
    Make predictions for multiple images.
    
    Args:
        request: Batch prediction request with list of base64 images
        top_k: Number of top predictions to return per image
        
    Returns:
        Batch prediction response
    """
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    if len(request.images) > 100:  # Limit batch size
        raise HTTPException(status_code=400, detail="Batch size too large (max 100)")
    
    predictions = []
    
    try:
        for i, image_data in enumerate(request.images):
            # Preprocess image
            image = preprocess_image(image_data)
            
            # Make prediction
            prediction_result = predict_single(image, top_k)
            
            # Create individual response
            pred_response = PredictionResponse(
                request_id=f"{request_id}_{i}",
                label=prediction_result["label"],
                probabilities=prediction_result["probabilities"],
                top_k=prediction_result["top_k"],
                model_version=MODEL_VERSION,
                processing_time_ms=prediction_result["processing_time_ms"]
            )
            
            predictions.append(pred_response)
        
        total_time = (time.time() - start_time) * 1000
        
        response = BatchPredictionResponse(
            request_id=request_id,
            predictions=predictions,
            total_processing_time_ms=total_time
        )
        
        # Log batch request in background
        background_tasks.add_task(
            log_request,
            {
                'request_id': request_id,
                'endpoint': '/predict_batch',
                'batch_size': len(request.images),
                'total_processing_time_ms': total_time,
                'predictions': [p.label for p in predictions]
            }
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Batch prediction error for request {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")


@app.post("/predict_file")
async def predict_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks,
    top_k: int = 3
):
    """
    Make prediction for uploaded image file.
    
    Args:
        file: Uploaded image file
        top_k: Number of top predictions to return
        
    Returns:
        Prediction response
    """
    request_id = str(uuid.uuid4())
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read file content
        file_content = await file.read()
        
        # Preprocess image
        image = preprocess_image(file_content)
        
        # Make prediction
        prediction_result = predict_single(image, top_k)
        
        response = PredictionResponse(
            request_id=request_id,
            label=prediction_result["label"],
            probabilities=prediction_result["probabilities"],
            top_k=prediction_result["top_k"],
            model_version=MODEL_VERSION,
            processing_time_ms=prediction_result["processing_time_ms"]
        )
        
        # Log request in background
        background_tasks.add_task(
            log_request,
            {
                'request_id': request_id,
                'endpoint': '/predict_file',
                'filename': file.filename,
                'processing_time_ms': prediction_result["processing_time_ms"],
                'prediction': prediction_result["label"]
            }
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"File prediction error for request {request_id}: {e}")
        raise HTTPException(status_code=500, detail=f"File prediction failed: {e}")


@app.get("/model/info")
async def model_info():
    """Get information about the loaded model."""
    if MODEL_PIPELINE is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    info = {
        "model_loaded": True,
        "model_version": MODEL_VERSION,
        "pipeline_steps": [step[0] for step in MODEL_PIPELINE.steps] if hasattr(MODEL_PIPELINE, 'steps') else [],
        "model_class": MODEL_PIPELINE.__class__.__name__
    }
    
    if MODEL_METADATA:
        info.update({
            "model_metadata": MODEL_METADATA
        })
    
    return info


@app.get("/stats")
async def get_stats():
    """Get API usage statistics."""
    if not REQUEST_LOG:
        return {"total_requests": 0, "endpoints": {}}
    
    total_requests = len(REQUEST_LOG)
    
    # Aggregate by endpoint
    endpoint_stats = {}
    for req in REQUEST_LOG:
        endpoint = req.get('endpoint', 'unknown')
        if endpoint not in endpoint_stats:
            endpoint_stats[endpoint] = {
                'count': 0,
                'avg_processing_time_ms': 0,
                'total_processing_time_ms': 0
            }
        
        endpoint_stats[endpoint]['count'] += 1
        proc_time = req.get('processing_time_ms', 0)
        endpoint_stats[endpoint]['total_processing_time_ms'] += proc_time
        endpoint_stats[endpoint]['avg_processing_time_ms'] = (
            endpoint_stats[endpoint]['total_processing_time_ms'] / endpoint_stats[endpoint]['count']
        )
    
    return {
        "total_requests": total_requests,
        "endpoints": endpoint_stats,
        "model_version": MODEL_VERSION
    }


@app.post("/model/reload")
async def reload_model(model_path: str = None):
    """Reload the model from disk."""
    if model_path is None:
        model_path = os.environ.get('MODEL_PATH', 'artifacts/models/softmax_pixels_pipeline.joblib')
    
    try:
        load_model(model_path)
        return {"message": "Model reloaded successfully", "model_version": MODEL_VERSION}
    except Exception as e:
        logger.error(f"Model reload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Model reload failed: {e}")


def create_app(model_path: str = None) -> FastAPI:
    """Create and configure the FastAPI app."""
    if model_path and os.path.exists(model_path):
        load_model(model_path)
    
    return app


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="MNIST Classification API Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--model-path", type=str, help="Path to model file")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    
    args = parser.parse_args()
    
    # Set model path environment variable if provided
    if args.model_path:
        os.environ['MODEL_PATH'] = args.model_path
    
    # Run server
    uvicorn.run(
        "src.serve:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="info"
    )