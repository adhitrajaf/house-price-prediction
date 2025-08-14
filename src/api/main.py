import os
import sys
import uuid
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import asyncio
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from contextlib import asynccontextmanager
import uvicorn

# Add src to path for imports
src_path = str(Path(__file__).parent.parent.parent)
sys.path.append(src_path)

from src.models.model import HousePriceModel
from src.data.data_processor import DataProcessor
from src.utils.logger import default_logger as logger, mlflow_logger
from src.utils.config import config
from src.api.schema import (
    PredictionRequest, 
    PredictionResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
    HealthResponse,
    ErrorResponse,
    ModelInfo,
    ModelsResponse
)

# Global variables for models and preprocessor
loaded_models: Dict[str, HousePriceModel] = {}
data_processor: Optional[DataProcessor] = None
default_model_name: str = "random_forest"

async def load_models_and_preprocessor():
    """Load trained models and preprocessor on startup"""
    global loaded_models, data_processor, default_model_name
    
    try:
        logger.info("Loading models and preprocessor...")
        
        # Load data processor
        data_processor = DataProcessor()
        
        try:
            data_processor.load_preprocessors()
            logger.info("Preprocessor loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load preprocessor: {str(e)}")
            logger.info("Preprocessor will be created when needed")
        
        # Load models
        models_path = Path("models/trained")
        if models_path.exists():
            for model_file in models_path.glob("*.pkl"):
                if model_file.name == "training_metadata.pkl":
                    continue
                
                try:
                    model_name = model_file.stem
                    model = HousePriceModel.load_model(str(model_file))
                    loaded_models[model_name] = model
                    logger.info(f"Loaded model: {model_name}")
                except Exception as e:
                    logger.error(f"Failed to load model {model_file}: {str(e)}")
        
        if not loaded_models:
            logger.warning("No pre-trained models found. Creating default models...")
            # Create default models (you might want to train these first)
            for model_type in config.model_params.keys():
                try:
                    model_params = config.model_params[model_type]
                    model = HousePriceModel(model_type, model_params)
                    loaded_models[model_type] = model
                    logger.info(f"Created default {model_type} model")
                except Exception as e:
                    logger.error(f"Failed to create {model_type}: {str(e)}")
        
        # Set default model
        if loaded_models:
            if default_model_name not in loaded_models:
                default_model_name = list(loaded_models.keys())[0]
            logger.info(f"Default model set to: {default_model_name}")
        else:
            logger.error("No models available!")
            
        logger.info("Model loading completed")
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        raise

async def shutdown_handler():
    """Cleanup on shutdown"""
    logger.info("Shutting down API...")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await load_models_and_preprocessor()
    yield
    # Shutdown
    await shutdown_handler()

# Create FastAPI app
app = FastAPI(
    title=str(config.get('api.title', "House Price Prediction API")),
    description=str(config.get('api.description', "API for predicting house prices using machine learning models")),
    version=str(config.get('api.version', "1.0.0")),
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
    root_path="/api"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]  # Configure appropriately for production
)

# Dependency for getting models
async def get_model(model_name: Optional[str] = None) -> HousePriceModel:
    """Get model by name or return default model"""
    if model_name is None:
        model_name = default_model_name
    
    if model_name not in loaded_models:
        raise HTTPException(
            status_code=404,
            detail=f"Model '{model_name}' not found. Available models: {list(loaded_models.keys())}"
        )
    
    model = loaded_models[model_name]
    if not model.is_fitted:
        raise HTTPException(
            status_code=500,
            detail=f"Model '{model_name}' is not trained"
        )
    
    return model

async def get_data_processor() -> DataProcessor:
    """Get data processor"""
    global data_processor
    
    if data_processor is None:
        raise HTTPException(
            status_code=500,
            detail="Data processor not available"
        )
    
    return data_processor

def create_error_response(error_type: str, message: str, details: Any = None) -> ErrorResponse:
    """Create standardized error response"""
    return ErrorResponse(
        error=error_type,
        message=message,
        details=details,
        timestamp=datetime.now().isoformat()
    )

def log_prediction_request(features: dict, prediction: float, model_name: str):
    """Log prediction request for monitoring"""
    mlflow_logger.log_prediction_request(features, prediction)
    logger.info(f"Prediction made: {prediction:.2f} using {model_name}")

# API Routes
@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "House Price Prediction API",
        "version": str(config.get('api.version', "1.0.0")),
        "timestamp": datetime.now().isoformat(),
        "endpoints": {
            "docs": "/docs",
            "health": "/health",
            "models": "/models",
            "predict": "/predict",
            "batch_predict": "/predict/batch"
        }
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    try:
        model_status = {}
        for model_name, model in loaded_models.items():
            model_status[model_name] = "loaded" if model.is_fitted else "not_trained"
        
        return HealthResponse(
            status="healthy",
            version=str(config.get('api.version', "1.0.0")),
            timestamp=datetime.now().isoformat(),
            model_status=model_status
        )
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Health check failed")

@app.get("/models", response_model=ModelsResponse)
async def get_available_models():
    """Get information about available models"""
    try:
        models_info = []
        
        for model_name, model in loaded_models.items():
            model_info = ModelInfo(
                name=model_name,
                type=model.model_type,
                status="ready" if model.is_fitted else "not_trained",
                metrics=None,  # Could be populated from training metadata
                last_trained=None  # Could be populated from training metadata
            )
            models_info.append(model_info)
        
        return ModelsResponse(
            models=models_info,
            default_model=default_model_name,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        logger.error(f"Error getting models info: {str(e)}")
        raise HTTPException(status_code=500, detail="Error retrieving models information")

@app.post("/predict", response_model=PredictionResponse)
async def predict_house_price(
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    model_name: Optional[str] = None,
    model: HousePriceModel = Depends(get_model),
    processor: DataProcessor = Depends(get_data_processor)
):
    """Predict house price for a single house"""
    try:
        # Generate prediction ID
        prediction_id = f"pred_{int(time.time() * 1000)}_{str(uuid.uuid4())[:8]}"
        
        # Convert request to DataFrame
        request_dict = request.dict(by_alias=True)
        df = pd.DataFrame([request_dict])
        
        # Preprocess data
        if processor.preprocessor is None:
            raise HTTPException(
                status_code=500,
                detail="Data preprocessor not fitted. Please train the model first."
            )
        
        X_processed = processor.transform(df)
        
        # Make prediction
        y_pred_transformed = model.predict(X_processed)
        
        # Inverse transform to get actual price
        if processor.target_transformer is not None:
            predicted_price = processor.inverse_transform_target(y_pred_transformed)[0]
        else:
            predicted_price = float(y_pred_transformed[0])
        
        # Create response
        response = PredictionResponse(
            predicted_price=float(predicted_price),
            confidence_interval=None,  # Could be implemented with prediction intervals
            model_used=model_name or default_model_name,
            prediction_id=prediction_id,
            timestamp=datetime.now().isoformat()
        )
        
        # Log prediction in background
        background_tasks.add_task(
            log_prediction_request,
            request_dict,
            predicted_price,
            model_name or default_model_name
        )
        
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error making prediction: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    model_name: Optional[str] = None,
    model: HousePriceModel = Depends(get_model),
    processor: DataProcessor = Depends(get_data_processor)
):
    """Predict house prices for multiple houses"""
    try:
        # Generate batch ID
        batch_id = f"batch_{int(time.time() * 1000)}_{str(uuid.uuid4())[:8]}"
        
        predictions = []
        
        # Convert requests to DataFrame
        request_dicts = [house.dict(by_alias=True) for house in request.houses]
        df = pd.DataFrame(request_dicts)
        
        # Preprocess data
        if processor.preprocessor is None:
            raise HTTPException(
                status_code=500,
                detail="Data preprocessor not fitted. Please train the model first."
            )
        
        X_processed = processor.transform(df)
        
        # Make predictions
        y_pred_transformed = model.predict(X_processed)
        
        # Inverse transform to get actual prices
        if processor.target_transformer is not None:
            predicted_prices = processor.inverse_transform_target(y_pred_transformed)
        else:
            predicted_prices = y_pred_transformed
        
        # Create individual prediction responses
        timestamp = datetime.now().isoformat()
        for i, (predicted_price, house_data) in enumerate(zip(predicted_prices, request_dicts)):
            prediction_id = f"pred_{int(time.time() * 1000)}_{i}_{str(uuid.uuid4())[:8]}"
            
            prediction_response = PredictionResponse(
                predicted_price=float(predicted_price),
                confidence_interval=None,
                model_used=model_name or default_model_name,
                prediction_id=prediction_id,
                timestamp=timestamp
            )
            predictions.append(prediction_response)
        
        # Create batch response
        batch_response = BatchPredictionResponse(
            predictions=predictions,
            batch_id=batch_id,
            total_predictions=len(predictions),
            timestamp=timestamp
        )
        
        # Log batch prediction in background
        background_tasks.add_task(
            logger.info,
            f"Batch prediction completed: {len(predictions)} predictions, batch_id: {batch_id}"
        )
        
        return batch_response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error making batch predictions: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Batch prediction failed: {str(e)}"
        )

# Add metrics endpoint for Prometheus monitoring
@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint"""
    # This is a basic implementation
    # In production, you'd use prometheus_client library
    metrics = [
        "# HELP api_requests_total Total number of API requests",
        "# TYPE api_requests_total counter",
        "api_requests_total 1",
        "",
        "# HELP models_loaded Number of models currently loaded",
        "# TYPE models_loaded gauge",
        f"models_loaded {len(loaded_models)}",
    ]
    
    return "\n".join(metrics)

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content=create_error_response(
            "NotFound",
            "The requested resource was not found",
            {"path": str(request.url.path)}
        ).dict()
    )

@app.exception_handler(422)
async def validation_error_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content=create_error_response(
            "ValidationError",
            "Invalid input data provided",
            {"errors": exc.errors()}
        ).dict()
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Internal server error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=create_error_response(
            "InternalServerError",
            "An internal server error occurred"
        ).dict()
    )

# Development server
if __name__ == "__main__":
    # Get config values with proper defaults and type conversion
    api_host = str(config.get('api.host', '0.0.0.0'))
    api_port = int(config.get('api.port', 8000))
    
    uvicorn.run(
        "main:app",
        host=api_host,
        port=api_port,
        reload=True,
        log_level="info"
    )