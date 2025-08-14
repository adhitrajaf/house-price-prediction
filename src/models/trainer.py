import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import joblib

from .model import HousePriceModel, ModelEnsemble
from ..utils.logger import default_logger as logger, mlflow_logger
from ..utils.config import config

class ModelTrainer:
    """Model training and experiment tracking with MLflow"""
    
    def __init__(self, experiment_name: str = None):
        self.experiment_name = experiment_name or config.mlflow_experiment_name
        self.model_configs = config.model_params
        self.models = {}
        self.best_model = None
        self.best_metrics = None
        
        # Setup MLflow
        self._setup_mlflow()
    
    def _setup_mlflow(self):
        """Setup MLflow tracking"""
        try:
            mlflow.set_tracking_uri(config.mlflow_tracking_uri)
            
            # Create or set experiment
            try:
                mlflow.create_experiment(self.experiment_name)
            except:
                pass  # Experiment might already exist
            
            mlflow.set_experiment(self.experiment_name)
            logger.info(f"MLflow setup completed. Experiment: {self.experiment_name}")
            
        except Exception as e:
            logger.error(f"Error setting up MLflow: {str(e)}")
            raise
    
    def train_single_model(
        self,
        model_type: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None,
        run_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Train a single model and log to MLflow
        
        Args:
            model_type: Type of model to train
            X_train, y_train: Training data
            X_test, y_test: Test data
            feature_names: Names of features
            run_name: Custom run name
        
        Returns:
            Dictionary containing model and metrics
        """
        try:
            # Get model parameters
            model_params = self.model_configs.get(model_type, {})
            run_name = run_name or f"{model_type}_experiment"
            
            with mlflow.start_run(run_name=run_name, nested=True) as run:
                # Log model parameters
                mlflow.log_params(model_params)
                mlflow.log_param("model_type", model_type)
                mlflow.log_param("train_size", X_train.shape[0])
                mlflow.log_param("test_size", X_test.shape[0])
                mlflow.log_param("n_features", X_train.shape[1])
                
                mlflow_logger.log_model_training(model_type, model_params)
                
                # Create and train model
                model = HousePriceModel(model_type, model_params)
                model.fit(X_train, y_train)
                
                # Evaluate on training set
                train_metrics = model.evaluate(X_train, y_train)
                train_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
                
                # Evaluate on test set
                test_metrics = model.evaluate(X_test, y_test)
                test_metrics = {f"test_{k}": v for k, v in test_metrics.items()}
                
                # Combine metrics
                all_metrics = {**train_metrics, **test_metrics}
                
                # Log metrics to MLflow
                mlflow.log_metrics(all_metrics)
                
                mlflow_logger.log_model_metrics(model_type, all_metrics)
                
                # Log feature importance if available
                feature_importance = model.get_feature_importance(feature_names)
                if feature_importance:
                    # Log top 10 most important features
                    top_features = dict(list(feature_importance.items())[:10])
                    for feature, importance in top_features.items():
                        mlflow.log_metric(f"importance_{feature}", importance)
                    
                    # Save feature importance as artifact
                    importance_df = pd.DataFrame([
                        {"feature": k, "importance": v} 
                        for k, v in feature_importance.items()
                    ])
                    importance_df.to_csv("feature_importance.csv", index=False)
                    mlflow.log_artifact("feature_importance.csv")
                
                # Log model
                model_path = f"models/{model_type}"
                mlflow.sklearn.log_model(
                    model.model,
                    model_path,
                    registered_model_name=f"house_price_{model_type}",
                    input_example=X_train[:5] if len(X_train) >= 5 else X_train
                )
                
                # Store model
                self.models[model_type] = {
                    'model': model,
                    'metrics': test_metrics,
                    'run_id': run.info.run_id,
                    'model_uri': f"runs:/{run.info.run_id}/{model_path}"
                }
                
                logger.info(f"Model {model_type} trained successfully")
                logger.info(f"Test RMSE: {test_metrics.get('test_rmse', 'N/A'):.4f}")
                logger.info(f"Test R²: {test_metrics.get('test_r2', 'N/A'):.4f}")
                
                return self.models[model_type]
                
        except Exception as e:
            logger.error(f"Error training {model_type}: {str(e)}")
            raise
    
    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train all configured models
        
        Args:
            X_train, y_train: Training data
            X_test, y_test: Test data
            feature_names: Names of features
        
        Returns:
            Dictionary of all trained models and their metrics
        """
        try:
            logger.info("Starting training for all models...")
            
            results = {}
            
            # Train each model type
            for model_type in self.model_configs.keys():
                try:
                    logger.info(f"Training {model_type}...")
                    result = self.train_single_model(
                        model_type=model_type,
                        X_train=X_train,
                        y_train=y_train,
                        X_test=X_test,
                        y_test=y_test,
                        feature_names=feature_names
                    )
                    results[model_type] = result
                    
                except Exception as e:
                    logger.error(f"Failed to train {model_type}: {str(e)}")
                    continue
            
            # Find best model
            self._find_best_model()
            
            # Create model comparison report
            self._create_comparison_report(X_test, y_test)
            
            logger.info("All models training completed")
            return results
            
        except Exception as e:
            logger.error(f"Error training all models: {str(e)}")
            raise
    
    def _find_best_model(self):
        """Find the best performing model based on test RMSE"""
        try:
            best_rmse = float('inf')
            best_model_name = None
            
            for model_name, model_info in self.models.items():
                test_rmse = model_info['metrics'].get('test_rmse', float('inf'))
                if test_rmse < best_rmse:
                    best_rmse = test_rmse
                    best_model_name = model_name
            
            if best_model_name:
                self.best_model = self.models[best_model_name]
                self.best_metrics = self.best_model['metrics']
                
                logger.info(f"Best model: {best_model_name} (RMSE: {best_rmse:.4f})")
                
        except Exception as e:
            logger.error(f"Error finding best model: {str(e)}")
    
    def _create_comparison_report(self, X_test: np.ndarray, y_test: np.ndarray):
        """Create model comparison report"""
        try:
            comparison_data = []
            
            for model_name, model_info in self.models.items():
                metrics = model_info['metrics']
                comparison_data.append({
                    'model': model_name,
                    'test_rmse': metrics.get('test_rmse', 0),
                    'test_mae': metrics.get('test_mae', 0),
                    'test_r2': metrics.get('test_r2', 0),
                    'test_mape': metrics.get('test_mape', 0)
                })
            
            # Create comparison DataFrame
            comparison_df = pd.DataFrame(comparison_data)
            comparison_df = comparison_df.sort_values('test_rmse')
            
            # Save as artifact
            comparison_df.to_csv("model_comparison.csv", index=False)
            
            # Log with MLflow (if in active run)
            try:
                mlflow.log_artifact("model_comparison.csv")
            except:
                pass  # Not in active run
            
            logger.info("Model comparison report created")
            logger.info("\n" + comparison_df.to_string(index=False))
            
        except Exception as e:
            logger.error(f"Error creating comparison report: {str(e)}")
    
    def create_ensemble(
        self,
        model_names: List[str] = None,
        weights: Dict[str, float] = None
    ) -> ModelEnsemble:
        """
        Create an ensemble of trained models
        
        Args:
            model_names: Names of models to include (default: all)
            weights: Weights for ensemble (default: equal weights)
        
        Returns:
            ModelEnsemble instance
        """
        try:
            if not self.models:
                raise ValueError("No trained models available")
            
            # Use all models if not specified
            if model_names is None:
                model_names = list(self.models.keys())
            
            # Select models
            selected_models = {
                name: self.models[name]['model'] 
                for name in model_names 
                if name in self.models
            }
            
            if not selected_models:
                raise ValueError("No valid models found for ensemble")
            
            # Create ensemble
            ensemble = ModelEnsemble(selected_models, weights)
            
            logger.info(f"Ensemble created with models: {list(selected_models.keys())}")
            return ensemble
            
        except Exception as e:
            logger.error(f"Error creating ensemble: {str(e)}")
            raise
    
    def get_best_model(self) -> Optional[Dict[str, Any]]:
        """Get the best performing model"""
        return self.best_model
    
    def get_model(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get specific model by name"""
        return self.models.get(model_name)
    
    def get_all_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all trained models"""
        return self.models
    
    def save_models(self, base_path: str = "models/trained"):
        """Save all trained models to disk"""
        try:
            base_path = Path(base_path)
            base_path.mkdir(parents=True, exist_ok=True)
            
            for model_name, model_info in self.models.items():
                model_path = base_path / f"{model_name}.pkl"
                model_info['model'].save_model(str(model_path))
            
            # Save training metadata
            metadata = {
                'best_model': self.best_model['model'].model_type if self.best_model else None,
                'model_names': list(self.models.keys()),
                'experiment_name': self.experiment_name
            }
            
            metadata_path = base_path / "training_metadata.pkl"
            joblib.dump(metadata, metadata_path)
            
            logger.info(f"All models saved to {base_path}")
            
        except Exception as e:
            logger.error(f"Error saving models: {str(e)}")
            raise
    
    def load_models(self, base_path: str = "models/trained"):
        """Load trained models from disk"""
        try:
            base_path = Path(base_path)
            
            if not base_path.exists():
                raise FileNotFoundError(f"Models directory not found: {base_path}")
            
            # Load metadata
            metadata_path = base_path / "training_metadata.pkl"
            if metadata_path.exists():
                metadata = joblib.load(metadata_path)
                self.experiment_name = metadata.get('experiment_name', self.experiment_name)
            
            # Load models
            for model_file in base_path.glob("*.pkl"):
                if model_file.name == "training_metadata.pkl":
                    continue
                
                model_name = model_file.stem
                model = HousePriceModel.load_model(str(model_file))
                
                self.models[model_name] = {
                    'model': model,
                    'metrics': {},  # Metrics not saved, would need evaluation
                    'run_id': None,
                    'model_uri': None
                }
            
            logger.info(f"Models loaded from {base_path}")
            
        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            raise