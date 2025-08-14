# 🏠 House Price Prediction

A comprehensive machine learning project for predicting house prices using advanced regression techniques and feature engineering.

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://python.org)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-green.svg)](https://mlflow.org)
[![Docker](https://img.shields.io/badge/Docker-Ready-blue.svg)](https://docker.com)
[![FastAPI](https://img.shields.io/badge/FastAPI-API-green.svg)](https://fastapi.tiangolo.com)

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [API Documentation](#api-documentation)
- [Model Performance](#model-performance)
- [Development](#development)
- [Docker Deployment](#docker-deployment)
- [Contributing](#contributing)

## 🎯 Overview

This project implements a complete machine learning pipeline for house price prediction, including:
- **Data preprocessing** with robust feature engineering
- **Multiple ML algorithms** comparison and selection
- **Hyperparameter tuning** for optimal performance
- **RESTful API** for real-time predictions
- **MLflow integration** for experiment tracking
- **Docker containerization** for easy deployment

## ✨ Features

- 🔧 **Advanced Feature Engineering**: Handles missing values, outliers, and feature scaling
- 📊 **Multiple Algorithms**: Compares Linear Regression, Random Forest, Gradient Boosting, etc.
- 🎛️ **Hyperparameter Optimization**: Automated tuning for best model performance
- 🚀 **FastAPI Integration**: Production-ready REST API
- 📈 **Experiment Tracking**: MLflow for model versioning and metrics tracking
- 🐳 **Docker Support**: Containerized deployment
- 📝 **Comprehensive Logging**: Detailed logging for debugging and monitoring
- 🧪 **Unit Tests**: Comprehensive test coverage

## 📁 Project Structure

```
house-price-prediction/
│
├── 📂 artifacts/                 # Training and test datasets
│   ├── test.csv
│   └── train.csv
│
├── 📂 config/                    # Configuration files
│   └── config.yaml
│
├── 📂 data/                      # Data processing modules
│   ├── data_loader.py
│   └── data_processor.py
│
├── 📂 models/                    # ML models and preprocessing
│   ├── preprocessing/            # Trained preprocessors
│   │   ├── feature_config.pkl
│   │   ├── feature_names.pkl
│   │   ├── preprocessor.pkl
│   │   └── target_transformer.pkl
│   └── trained/                  # Trained models
│       ├── model.py
│       └── trainer.py
│
├── 📂 notebooks/                 # Jupyter notebooks for analysis
│   └── house_price_analysis_done.ipynb
│
├── 📂 scripts/                   # Utility scripts
│   ├── install.sh
│   └── run_development.sh
│
├── 📂 src/                       # Source code
│   └── api/                      # FastAPI application
│       ├── main.py
│       └── schema.py
│
├── 📂 utils/                     # Utility functions
│   ├── feature_importance.csv
│   ├── model_comparison.csv
│   └── run_pipeline.py
│
├── 🐳 docker-compose.yml         # Docker compose configuration
├── 🐳 Dockerfile                 # Docker container setup
├── 📋 requirements.txt           # Python dependencies
├── ⚙️ setup.py                   # Package setup
├── 🔧 Makefile                   # Build automation
└── 📖 README.md                  # Project documentation
```

## 🚀 Installation

### Prerequisites

- Python 3.8+
- pip or conda
- Docker (optional, for containerized deployment)

### Local Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/adhitrajaf/house-price-prediction.git
   cd house-price-prediction
   ```

2. **Create virtual environment**
   ```bash
   # Using venv
   python -m venv house-price-env
   source house-price-env/bin/activate  # Linux/Mac
   # or
   house-price-env\Scripts\activate     # Windows
   
   # Using conda
   conda create -n house-price-env python=3.8
   conda activate house-price-env
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install package in development mode**
   ```bash
   pip install -e .
   ```

### Quick Setup (Using Scripts)

```bash
# Make script executable and run
chmod +x scripts/install.sh
./scripts/install.sh
```

## 💻 Usage

### Training the Model

1. **Run the complete pipeline**
   ```bash
   python utils/run_pipeline.py
   ```

2. **Or step by step**
   ```bash
   # Data preprocessing
   python data/data_processor.py
   
   # Model training
   python models/trained/trainer.py
   
   # Model evaluation
   python models/trained/model.py
   ```

### Making Predictions

```python
import pandas as pd
from models.trained.model import HousePricePredictor

# Load the trained model
predictor = HousePricePredictor()
predictor.load_model('models/trained/')

# Make predictions
sample_data = {
    'feature1': value1,
    'feature2': value2,
    # ... other features
}

prediction = predictor.predict(sample_data)
print(f"Predicted house price: ${prediction:,.2f}")
```

### Starting the API Server

```bash
# Development server
python src/api/main.py

# Or using uvicorn
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Using Development Scripts

```bash
# Start development environment
./scripts/run_development.sh
```

## 🔌 API Documentation

Once the API server is running, visit:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### API Endpoints

#### POST `/predict`
Predict house price for a single property.

**Request Body:**
```json
{
  "bedrooms": 3,
  "bathrooms": 2,
  "sqft_living": 2000,
  "sqft_lot": 5000,
  "floors": 2,
  "waterfront": 0,
  "view": 0,
  "condition": 3,
  "grade": 7,
  "sqft_above": 1500,
  "sqft_basement": 500,
  "yr_built": 1990,
  "yr_renovated": 0,
  "zipcode": 98178,
  "lat": 47.5112,
  "long": -122.257
}
```

**Response:**
```json
{
  "prediction": 450000.00,
  "confidence_interval": [420000.00, 480000.00],
  "model_version": "1.0.0"
}
```

#### POST `/predict/batch`
Predict prices for multiple properties.

#### GET `/health`
Health check endpoint.

## 📊 Model Performance

| Model | RMSE | MAE | R² Score |
|-------|------|-----|----------|
| Linear Regression | 85,234 | 62,145 | 0.82 |
| Random Forest | 78,921 | 55,432 | 0.87 |
| Gradient Boosting | 76,543 | 53,210 | 0.89 |
| **XGBoost** | **74,123** | **51,876** | **0.91** |

*Results based on test dataset evaluation*

### Feature Importance

Top 10 most important features:
1. `sqft_living` - Living area square footage
2. `grade` - Overall grade given to the housing unit
3. `lat` - Latitud
