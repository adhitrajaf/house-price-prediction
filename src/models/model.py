import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Dict, Any, Optional, Tuple
import joblib
from pathlib import Path

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from ..utils.logger import default_logger as logger
from ..utils.config import config

class HousePriceModel:
    """Base class for house price prediction models"""
    
    def __init__(self, model_type: str, model_params: Dict[str, Any] = None):
        self.model_type = model_type
        self.model_params = model_params or {}
        self.model = None
        self.is_fitted = False
        
        # Initialize model based on type
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the specific model type"""
        if self.model_type == "random_forest":
            self.model = RandomForestRegressor(**self.model_params)
        elif self.model_type == "gradient_boosting":
            self.model = GradientBoostingRegressor(**self.model_params)
        elif self.model_type == "linear_regression":
            self.model = LinearRegression(**self.model_params)
        elif self.model_type == "decision_tree":
            self.model = DecisionTreeRegressor(**self.model_params)
        elif self.model_type == "xgboost":
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not available. Please install xgboost package.")
            self.model = xgb.XGBRegressor(**self.model_params)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'HousePriceModel':
        """
        Fit the model to training data
        
        Args:
            X: Features
            y: Target values
        
        Returns:
            Self for method chaining
        """
        try:
            logger.info(f"Training {self.model_type} model...")
            self.model.fit(X, y)
            self.is_fitted = True
            logger.info(f"{self.model_type} model training completed")
            return self
            
        except Exception as e:
            logger.error(f"Error training {self.model_type}: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions
        
        Args:
            X: Features
        
        Returns:
            Predictions
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        try:
            predictions = self.model.predict(X)
            return predictions
            
        except Exception as e:
            logger.error(f"Error making predictions with {self.model_type}: {str(e)}")
            raise
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            X: Features
            y_true: True target values
        
        Returns:
            Dictionary of evaluation metrics
        """
        try:
            y_pred = self.predict(X)
            
            metrics = {
                'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
                'mae': mean_absolute_error(y_true, y_pred),
                'r2': r2_score(y_true, y_pred),
                'mse': mean_squared_error(y_true, y_pred)
            }
            
            # Additional regression metrics
            metrics['mape'] = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
            
            # Residual analysis
            residuals = y_true - y_pred
            metrics['mean_residual'] = np.mean(residuals)
            metrics['std_residual'] = np.std(residuals)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating {self.model_type}: {str(e)}")
            raise
    
    def get_feature_importance(self, feature_names: Optional[list] = None) -> Optional[Dict[str, float]]:
        """
        Get feature importance if available
        
        Args:
            feature_names: Names of features
        
        Returns:
            Dictionary of feature importance or None if not available
        """
        if not self.is_fitted:
            raise ValueError("Model not fitted. Call fit() first.")
        
        try:
            importance = None
            
            if hasattr(self.model, 'feature_importances_'):
                importance = self.model.feature_importances_
            elif hasattr(self.model, 'coef_'):
                importance = np.abs(self.model.coef_)
            
            if importance is not None and feature_names is not None:
                importance_dict = dict(zip(feature_names, importance))
                # Sort by importance
                importance_dict = dict(sorted(importance_dict.items(), 
                                            key=lambda x: x[1], reverse=True))
                return importance_dict
            elif importance is not None:
                return {f"feature_{i}": imp for i, imp in enumerate(importance)}
            
            return None
            
        except Exception as e:
            logger.error(f"Error getting feature importance for {self.model_type}: {str(e)}")
            return None
    
    def save_model(self, filepath: str):
        """Save model to disk"""
        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({
                'model': self.model,
                'model_type': self.model_type,
                'model_params': self.model_params,
                'is_fitted': self.is_fitted
            }, filepath)
            logger.info(f"Model saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise
    
    @classmethod
    def load_model(cls, filepath: str) -> 'HousePriceModel':
        """Load model from disk"""
        try:
            model_data = joblib.load(filepath)
            
            # Create instance
            instance = cls(
                model_type=model_data['model_type'],
                model_params=model_data['model_params']
            )
            
            # Load the fitted model
            instance.model = model_data['model']
            instance.is_fitted = model_data['is_fitted']
            
            logger.info(f"Model loaded from {filepath}")
            return instance
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        info = {
            'model_type': self.model_type,
            'model_params': self.model_params,
            'is_fitted': self.is_fitted,
            'model_class': self.model.__class__.__name__ if self.model else None
        }
        
        # Add model-specific info
        if self.is_fitted:
            if hasattr(self.model, 'n_features_in_'):
                info['n_features'] = self.model.n_features_in_
            
            if self.model_type == "random_forest":
                info['n_estimators'] = self.model.n_estimators
                info['max_depth'] = self.model.max_depth
            elif self.model_type == "gradient_boosting":
                info['n_estimators'] = self.model.n_estimators
                info['learning_rate'] = self.model.learning_rate
                info['max_depth'] = self.model.max_depth
        
        return info

class ModelEnsemble:
    """Ensemble of multiple models for improved predictions"""
    
    def __init__(self, models: Dict[str, HousePriceModel], weights: Optional[Dict[str, float]] = None):
        self.models = models
        self.weights = weights or {name: 1.0 for name in models.keys()}
        self.is_fitted = False
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit all models in ensemble"""
        try:
            logger.info("Training ensemble models...")
            
            for name, model in self.models.items():
                logger.info(f"Training {name}...")
                model.fit(X, y)
            
            self.is_fitted = True
            logger.info("Ensemble training completed")
            
        except Exception as e:
            logger.error(f"Error training ensemble: {str(e)}")
            raise
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make ensemble predictions"""
        if not self.is_fitted:
            raise ValueError("Ensemble not fitted. Call fit() first.")
        
        try:
            predictions = []
            total_weight = sum(self.weights.values())
            
            for name, model in self.models.items():
                pred = model.predict(X)
                weight = self.weights[name] / total_weight
                predictions.append(pred * weight)
            
            ensemble_pred = np.sum(predictions, axis=0)
            return ensemble_pred
            
        except Exception as e:
            logger.error(f"Error making ensemble predictions: {str(e)}")
            raise
    
    def evaluate(self, X: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
        """Evaluate ensemble and individual models"""
        try:
            results = {}
            
            # Evaluate individual models
            for name, model in self.models.items():
                results[name] = model.evaluate(X, y_true)
            
            # Evaluate ensemble
            ensemble_pred = self.predict(X)
            results['ensemble'] = {
                'rmse': np.sqrt(mean_squared_error(y_true, ensemble_pred)),
                'mae': mean_absolute_error(y_true, ensemble_pred),
                'r2': r2_score(y_true, ensemble_pred),
                'mse': mean_squared_error(y_true, ensemble_pred),
                'mape': np.mean(np.abs((y_true - ensemble_pred) / y_true)) * 100
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating ensemble: {str(e)}")
            raise