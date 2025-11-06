# MNIST Mini Project

A complete end-to-end MNIST classification pipeline with multiple models, hyperparameter tuning, experiment tracking, and production deployment capabilities.

## 🚀 Features

- **Multiple ML Models**: Softmax, SVM, Random Forest, XGBoost, LightGBM
- **Feature Engineering**: Pixel, PCA, HOG, CNN embeddings
- **Hyperparameter Search**: Grid, Random, Optuna optimization
- **Experiment Tracking**: MLflow integration
- **Model Serving**: FastAPI REST API
- **Interactive Dashboard**: Streamlit web interface
- **Production Ready**: Docker, CI/CD, monitoring
- **Comprehensive Testing**: Unit tests, integration tests, API tests

## 📁 Project Structure

```
mnist-mini/
├── src/
│   ├── data_features.py     # Data loading and feature extraction
│   ├── models.py           # Model factories and training
│   ├── train.py            # Training orchestrator
│   ├── eval_viz.py         # Evaluation and visualization
│   ├── serve.py            # FastAPI server
│   └── utils.py            # Utilities and MLflow helpers
├── tests/                  # Comprehensive test suite
├── app.py                  # Streamlit dashboard
├── requirements.txt        # Python dependencies
├── Dockerfile             # Container configuration
├── docker-compose.yml     # Multi-service deployment
└── .github/workflows/     # CI/CD pipeline
```

## 🛠️ Installation

### Local Development

1. **Clone the repository**
```bash
git clone <repository-url>
cd mnist-mini
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Create directories**
```bash
mkdir -p artifacts/models artifacts/plots data
```

### Docker Deployment

1. **Build and run with Docker Compose**
```bash
docker-compose up --build
```

This starts:
- FastAPI server on http://localhost:8000
- Streamlit dashboard on http://localhost:8501
- MLflow tracking on http://localhost:5000

## 🎯 Quick Start

### 1. Train Models

Train a quick model for testing:
```bash
python -m src.train --models softmax --feature-mode pixels --quick
```

Train multiple models with full hyperparameter search:
```bash
python -m src.train --models softmax svm random_forest --feature-mode pixels --search grid
```

Available options:
- **Models**: `softmax`, `svm`, `linear_svm`, `random_forest`, `xgboost`, `lightgbm`
- **Features**: `pixels`, `pca`, `hog`, `embed`
- **Search**: `grid`, `random`, `optuna`

### 2. Start API Server

```bash
python -m src.serve --host 0.0.0.0 --port 8000
```

Test the API:
```bash
curl http://localhost:8000/health
```

### 3. Launch Dashboard

```bash
streamlit run app.py
```

Visit http://localhost:8501 for the interactive dashboard.

## 📊 Model Performance

The project supports training and comparing multiple models:

| Model | Feature | Accuracy | F1-Score | Training Time |
|-------|---------|----------|----------|---------------|
| Softmax | Pixels | ~92% | ~91% | ~30s |
| SVM | HOG | ~94% | ~93% | ~2m |
| Random Forest | Pixels | ~96% | ~95% | ~1m |
| XGBoost | PCA | ~97% | ~96% | ~3m |

*Results may vary based on hyperparameter search and data splits.*

## 🔧 Configuration

### Training Configuration

Create a `config.json` file:
```json
{
    "models": ["softmax", "random_forest", "xgboost"],
    "feature_mode": "pixels",
    "search": "optuna",
    "search_kwargs": {
        "n_trials": 100
    },
    "quick_search": false,
    "seed": 42
}
```

Run with config:
```bash
python -m src.train --config config.json
```

### Environment Variables

- `MODEL_PATH`: Path to saved model for serving
- `MLFLOW_TRACKING_URI`: MLflow tracking server URI
- `ARTIFACTS_DIR`: Directory for saving artifacts

## 🧪 Testing

Run the complete test suite:
```bash
pytest tests/ -v --cov=src
```

Run specific test categories:
```bash
pytest tests/test_data.py -v        # Data processing tests
pytest tests/test_models.py -v      # Model training tests
pytest tests/test_api.py -v         # API endpoint tests
```

## 📈 Experiment Tracking

The project uses MLflow for comprehensive experiment tracking:

1. **View experiments**:
   ```bash
   mlflow ui --backend-store-uri ./mlruns
   ```

2. **Track metrics**:
   - Training/validation accuracy and F1 scores
   - Hyperparameter configurations
   - Model artifacts and plots
   - Training times and metadata

3. **Compare models**: Use the MLflow UI or Streamlit dashboard

## 🚀 API Usage

### Health Check
```bash
curl http://localhost:8000/health
```

### Single Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"image_data": "base64_encoded_image"}'
```

### Batch Prediction
```bash
curl -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d '{"images": ["base64_1", "base64_2"]}'
```

### File Upload
```bash
curl -X POST http://localhost:8000/predict_file \
  -F "file=@digit.png"
```

## 🎨 Streamlit Dashboard

The dashboard provides:

- **Model Testing**: Upload images and get predictions
- **Data Exploration**: Visualize MNIST dataset
- **Model Comparison**: Compare performance metrics
- **Interactive Plots**: Confusion matrices, ROC curves, t-SNE

## 🐳 Docker Deployment

### Single Container
```bash
docker build -t mnist-mini .
docker run -p 8000:8000 mnist-mini
```

### Multi-Service with Docker Compose
```bash
docker-compose up --build
```

Services:
- `api`: FastAPI server
- `dashboard`: Streamlit interface  
- `mlflow`: Experiment tracking
- `trainer`: Training service (on-demand)

### Production Deployment
```bash
# Start only core services
docker-compose up api dashboard mlflow

# Run training separately
docker-compose run --rm trainer
```

## 🔄 CI/CD Pipeline

The GitHub Actions workflow includes:

1. **Code Quality**: Black, isort, ruff
2. **Testing**: Unit tests with coverage
3. **Smoke Testing**: Quick training validation
4. **Docker Build**: Multi-platform images
5. **Deployment**: Staging and production

## 📝 Development

### Code Style
```bash
black src/ tests/ app.py
isort src/ tests/ app.py
ruff check src/ tests/ app.py
```

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

### Adding New Models

1. Add model factory in `src/models.py`:
```python
def my_model():
    estimator = MyClassifier()
    param_grid = {'param': [1, 2, 3]}
    return "my_model", estimator, param_grid
```

2. Register in `get_model_factory()` function
3. Add tests in `tests/test_models.py`

## 🐛 Troubleshooting

### Common Issues

1. **ImportError**: Ensure all dependencies are installed
   ```bash
   pip install -r requirements.txt
   ```

2. **Model not found**: Train a model first
   ```bash
   python -m src.train --models softmax --quick
   ```

3. **Port conflicts**: Change ports in docker-compose.yml
4. **Memory issues**: Reduce batch sizes or use `--quick` mode

### Debug Mode

Enable verbose logging:
```bash
export PYTHONPATH=.
python -m src.train --models softmax --quick -v
```

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📞 Support

For questions or issues:
- Create an issue on GitHub
- Check the troubleshooting section
- Review the test files for usage examples

---

**Built with ❤️ for machine learning education and production deployment**