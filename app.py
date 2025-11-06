"""
Streamlit dashboard for MNIST classification models.
Provides interactive interface for testing models, visualizing results, and exploring data.
"""

import os
import json
import time
import base64
from io import BytesIO
from typing import Dict, List, Any, Optional

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image, ImageDraw
import requests
import joblib

# Local imports
from src.data_features import load_mnist, build_features
from src.utils import load_pipeline, ModelRegistry
from src.eval_viz import plot_confusion_matrix, plot_tsne, evaluate
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="MNIST Classification Dashboard",
    page_icon="🔢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        color: #28a745;
        font-weight: bold;
    }
    .error-message {
        color: #dc3545;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data(n_samples: int = 1000):
    """Load sample MNIST data for testing."""
    try:
        X, y = load_mnist()
        # Random sample
        idx = np.random.choice(len(X), min(n_samples, len(X)), replace=False)
        return X[idx], y[idx]
    except Exception as e:
        st.error(f"Failed to load MNIST data: {e}")
        return None, None

@st.cache_resource
def load_model_pipeline(model_path: str):
    """Load model pipeline with caching."""
    try:
        return load_pipeline(model_path)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None

def get_available_models():
    """Get list of available trained models."""
    models_dir = "artifacts/models"
    if not os.path.exists(models_dir):
        return []
    
    models = []
    for file in os.listdir(models_dir):
        if file.endswith('_pipeline.joblib'):
            model_info = file.replace('_pipeline.joblib', '').split('_')
            if len(model_info) >= 2:
                models.append({
                    'name': '_'.join(model_info[:-1]),
                    'feature_mode': model_info[-1],
                    'path': os.path.join(models_dir, file),
                    'display_name': f"{model_info[0]} ({model_info[-1]})"
                })
    
    return models

def draw_digit():
    """Create a drawing canvas for digit input."""
    st.subheader("✏️ Draw a Digit")
    
    # Canvas size
    canvas_size = 280  # 10x the MNIST size for better drawing
    
    # Create a white canvas
    if 'canvas' not in st.session_state:
        st.session_state.canvas = Image.new('RGB', (canvas_size, canvas_size), 'white')
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Note: This is a simplified drawing interface
        # In a full implementation, you'd use streamlit-drawable-canvas
        st.info("👆 Upload an image or use the file uploader below for digit recognition")
        
        # File uploader as alternative
        uploaded_file = st.file_uploader(
            "Upload a digit image",
            type=['png', 'jpg', 'jpeg'],
            help="Upload a 28x28 grayscale image of a handwritten digit"
        )
        
        if uploaded_file is not None:
            return Image.open(uploaded_file)
    
    with col2:
        if st.button("Clear Canvas"):
            st.session_state.canvas = Image.new('RGB', (canvas_size, canvas_size), 'white')
            st.rerun()
    
    return None

def preprocess_drawn_image(image: Image.Image) -> np.ndarray:
    """Preprocess drawn image for model prediction."""
    # Convert to grayscale
    image = image.convert('L')
    
    # Resize to 28x28
    image = image.resize((28, 28), Image.Resampling.LANCZOS)
    
    # Convert to numpy array
    img_array = np.array(image, dtype=np.float32)
    
    # Invert colors (MNIST digits are white on black)
    img_array = 255 - img_array
    
    return img_array

def predict_with_api(image: np.ndarray, api_url: str = "http://localhost:8000") -> Dict:
    """Make prediction using API endpoint."""
    try:
        # Convert image to base64
        img_pil = Image.fromarray(image.astype(np.uint8), mode='L')
        buffer = BytesIO()
        img_pil.save(buffer, format='PNG')
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        
        # Make API request
        response = requests.post(
            f"{api_url}/predict",
            json={"image_data": img_b64},
            timeout=10
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            return {"error": f"API request failed: {response.status_code}"}
            
    except Exception as e:
        return {"error": f"API request failed: {e}"}

def predict_with_local_model(image: np.ndarray, model_pipeline) -> Dict:
    """Make prediction using locally loaded model."""
    try:
        # Reshape for model input
        img_flat = image.reshape(1, -1)
        
        # Predict
        prediction = model_pipeline.predict(img_flat)[0]
        probabilities = model_pipeline.predict_proba(img_flat)[0]
        
        # Get top-3 predictions
        top_indices = np.argsort(probabilities)[::-1][:3]
        top_k = [
            {"label": int(idx), "probability": float(probabilities[idx])}
            for idx in top_indices
        ]
        
        return {
            "label": int(prediction),
            "probabilities": probabilities.tolist(),
            "top_k": top_k
        }
        
    except Exception as e:
        return {"error": f"Local prediction failed: {e}"}

def display_prediction_results(result: Dict, image: np.ndarray):
    """Display prediction results."""
    if "error" in result:
        st.error(f"❌ {result['error']}")
        return
    
    col1, col2, col3 = st.columns([1, 2, 2])
    
    with col1:
        st.image(image, caption="Input Image", width=150, clamp=True)
    
    with col2:
        st.markdown(f"### Predicted Digit: **{result['label']}**")
        confidence = max(result['probabilities'])
        st.markdown(f"**Confidence:** {confidence:.2%}")
        
        # Progress bar for confidence
        st.progress(confidence)
    
    with col3:
        st.markdown("### Top 3 Predictions")
        for i, pred in enumerate(result['top_k']):
            st.markdown(f"**{i+1}.** Digit {pred['label']}: {pred['probability']:.2%}")

def show_model_comparison():
    """Show model comparison from training results."""
    st.header("📊 Model Comparison")
    
    comparison_file = "artifacts/model_comparison.csv"
    if os.path.exists(comparison_file):
        df = pd.read_csv(comparison_file)
        
        # Display metrics table
        st.subheader("Performance Metrics")
        st.dataframe(df, use_container_width=True)
        
        # Visualizations
        if len(df) > 1:
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(8, 6))
                df_plot = df.nlargest(10, 'accuracy')  # Top 10 models
                bars = ax.bar(range(len(df_plot)), df_plot['accuracy'])
                ax.set_xlabel('Model')
                ax.set_ylabel('Accuracy')
                ax.set_title('Model Accuracy Comparison')
                ax.set_xticks(range(len(df_plot)))
                ax.set_xticklabels([f"{row['model_name']}\n({row['feature_mode']})" 
                                   for _, row in df_plot.iterrows()], rotation=45)
                
                # Add value labels on bars
                for i, (bar, acc) in enumerate(zip(bars, df_plot['accuracy'])):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                           f'{acc:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                fig, ax = plt.subplots(figsize=(8, 6))
                df_plot = df.nlargest(10, 'f1_macro')
                bars = ax.bar(range(len(df_plot)), df_plot['f1_macro'], color='orange')
                ax.set_xlabel('Model')
                ax.set_ylabel('F1-Macro Score')
                ax.set_title('Model F1-Macro Comparison')
                ax.set_xticks(range(len(df_plot)))
                ax.set_xticklabels([f"{row['model_name']}\n({row['feature_mode']})" 
                                   for _, row in df_plot.iterrows()], rotation=45)
                
                # Add value labels on bars
                for i, (bar, f1) in enumerate(zip(bars, df_plot['f1_macro'])):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                           f'{f1:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
    else:
        st.info("No model comparison data found. Train some models first!")

def show_data_exploration():
    """Show data exploration interface."""
    st.header("🔍 Data Exploration")
    
    # Load sample data
    with st.spinner("Loading MNIST data..."):
        X, y = load_sample_data(1000)
    
    if X is None:
        return
    
    # Basic statistics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Samples", len(X))
    with col2:
        st.metric("Image Size", "28×28")
    with col3:
        st.metric("Classes", len(np.unique(y)))
    with col4:
        st.metric("Features", X.shape[1] if X.ndim == 2 else np.prod(X.shape[1:]))
    
    # Class distribution
    st.subheader("Class Distribution")
    class_counts = pd.Series(y).value_counts().sort_index()
    
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        class_counts.plot(kind='bar', ax=ax)
        ax.set_xlabel('Digit')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Digits')
        plt.xticks(rotation=0)
        st.pyplot(fig)
    
    with col2:
        st.dataframe(class_counts.to_frame('Count'), use_container_width=True)
    
    # Sample images
    st.subheader("Sample Images")
    n_samples_per_class = st.slider("Samples per class", 1, 5, 3)
    
    fig, axes = plt.subplots(10, n_samples_per_class, figsize=(n_samples_per_class*2, 20))
    
    for digit in range(10):
        digit_indices = np.where(y == digit)[0]
        sample_indices = np.random.choice(digit_indices, min(n_samples_per_class, len(digit_indices)), replace=False)
        
        for i, idx in enumerate(sample_indices):
            ax = axes[digit, i] if n_samples_per_class > 1 else axes[digit]
            
            if X.ndim == 3:
                ax.imshow(X[idx], cmap='gray')
            else:
                ax.imshow(X[idx].reshape(28, 28), cmap='gray')
            
            ax.set_title(f'Label: {y[idx]}')
            ax.axis('off')
    
    plt.tight_layout()
    st.pyplot(fig)
    
    # Feature visualization option
    if st.checkbox("Show Feature Visualizations"):
        feature_mode = st.selectbox("Feature Mode", ['pixels', 'pca', 'hog'])
        
        if st.button("Generate Visualization"):
            with st.spinner(f"Generating {feature_mode} features..."):
                # Use subset for visualization
                X_subset = X[:200]
                y_subset = y[:200]
                
                if feature_mode == 'pca':
                    X_feat = build_features(X_subset, mode='pca', n_components=2)
                    
                    fig, ax = plt.subplots(figsize=(10, 8))
                    scatter = ax.scatter(X_feat[:, 0], X_feat[:, 1], c=y_subset, cmap='tab10')
                    ax.set_xlabel('PC1')
                    ax.set_ylabel('PC2')
                    ax.set_title('PCA Visualization')
                    plt.colorbar(scatter)
                    st.pyplot(fig)
                
                elif feature_mode == 'tsne':
                    # This would be computationally expensive, so we'll skip for now
                    st.info("t-SNE visualization would be computationally expensive. Use the model comparison section for pre-computed visualizations.")

def main():
    """Main Streamlit application."""
    # Header
    st.markdown('<h1 class="main-header">🔢 MNIST Classification Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["🎯 Model Testing", "📊 Model Comparison", "🔍 Data Exploration", "⚙️ Settings"]
    )
    
    if page == "🎯 Model Testing":
        st.header("🎯 Model Testing")
        
        # Model selection
        available_models = get_available_models()
        
        if not available_models:
            st.warning("⚠️ No trained models found. Please train some models first using `python -m src.train`")
            return
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            selected_model = st.selectbox(
                "Select a model",
                available_models,
                format_func=lambda x: x['display_name']
            )
        
        with col2:
            use_api = st.checkbox("Use API", help="Use FastAPI server for predictions")
            if use_api:
                api_url = st.text_input("API URL", "http://localhost:8000")
        
        # Load model if not using API
        model_pipeline = None
        if not use_api:
            with st.spinner("Loading model..."):
                model_pipeline = load_model_pipeline(selected_model['path'])
            
            if model_pipeline is None:
                st.error("Failed to load model!")
                return
        
        # Image input
        st.subheader("Input Image")
        
        # Tabs for different input methods
        tab1, tab2, tab3 = st.tabs(["📁 Upload Image", "🎲 Random Sample", "🎨 Draw (Future)"])
        
        input_image = None
        
        with tab1:
            uploaded_file = st.file_uploader(
                "Choose an image file",
                type=['png', 'jpg', 'jpeg'],
                help="Upload a 28x28 grayscale image of a handwritten digit"
            )
            
            if uploaded_file is not None:
                input_image = preprocess_drawn_image(Image.open(uploaded_file))
        
        with tab2:
            if st.button("Get Random Sample"):
                X_sample, y_sample = load_sample_data(100)
                if X_sample is not None:
                    idx = np.random.randint(len(X_sample))
                    input_image = X_sample[idx]
                    st.info(f"True label: {y_sample[idx]}")
        
        with tab3:
            st.info("🚧 Drawing interface would be implemented with streamlit-drawable-canvas in a full version")
        
        # Make prediction if image is available
        if input_image is not None:
            st.subheader("Prediction Results")
            
            if use_api:
                result = predict_with_api(input_image, api_url)
            else:
                result = predict_with_local_model(input_image, model_pipeline)
            
            display_prediction_results(result, input_image)
            
            # Show probability distribution
            if "probabilities" in result:
                st.subheader("Probability Distribution")
                prob_df = pd.DataFrame({
                    'Digit': range(10),
                    'Probability': result['probabilities']
                })
                
                fig, ax = plt.subplots(figsize=(10, 6))
                bars = ax.bar(prob_df['Digit'], prob_df['Probability'])
                ax.set_xlabel('Digit')
                ax.set_ylabel('Probability')
                ax.set_title('Prediction Probabilities')
                
                # Highlight the predicted digit
                predicted_digit = result['label']
                bars[predicted_digit].set_color('red')
                
                plt.xticks(range(10))
                st.pyplot(fig)
    
    elif page == "📊 Model Comparison":
        show_model_comparison()
    
    elif page == "🔍 Data Exploration":
        show_data_exploration()
    
    elif page == "⚙️ Settings":
        st.header("⚙️ Settings")
        
        st.subheader("Model Registry")
        registry = ModelRegistry()
        if registry.registry:
            st.json(registry.registry)
        else:
            st.info("No models registered yet.")
        
        st.subheader("System Information")
        st.info(f"Artifacts directory: {os.path.abspath('artifacts')}")
        st.info(f"Models directory: {os.path.abspath('artifacts/models')}")
        
        # Clear cache button
        if st.button("Clear Cache"):
            st.cache_data.clear()
            st.cache_resource.clear()
            st.success("Cache cleared!")

if __name__ == "__main__":
    main()