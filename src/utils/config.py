import yaml
import os
from pathlib import Path
from typing import Dict, Any, List

class Config:
    """Configuration management class"""
    
    def __init__(self, config_path: str = None):
        if config_path is None:
            # Look for config file in multiple possible locations
            possible_paths = [
                # Current directory
                Path("config.yaml"),
                # Project root (assuming this file is in src/utils/)
                Path(__file__).parent.parent.parent / "config.yaml",
                # Config directory
                Path(__file__).parent.parent.parent / "config" / "config.yaml",
                # Relative to current working directory
                Path.cwd() / "config.yaml",
            ]
            
            config_path = None
            for path in possible_paths:
                if path.exists():
                    config_path = path
                    break
        
        if config_path is None:
            # Create default config if no file found
            self._config = self._create_default_config()
        else:
            self.config_path = Path(config_path)
            self._config = self._load_config()
    
    def _create_default_config(self) -> Dict[str, Any]:
        """Create default configuration"""
        return {
            'data_path': 'artifacts/train.csv',
            'test_data_path': 'artifacts/test.csv',
            'preprocessing_path': 'models/preprocessing',
            'mlflow': {
                'tracking_uri': 'sqlite:///mlflow.db',
                'experiment_name': 'house_price_prediction'
            },
            'model_params': {
                'random_forest': {
                    'n_estimators': 100,
                    'max_depth': 15,
                    'min_samples_split': 2,
                    'random_state': 42
                },
                'gradient_boosting': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 6,
                    'random_state': 42
                },
                'linear_regression': {
                    'fit_intercept': True,
                    'normalize': False
                },
                'xgboost': {
                    'n_estimators': 100,
                    'learning_rate': 0.1,
                    'max_depth': 6,
                    'random_state': 42
                }
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'title': 'House Price Prediction API',
                'description': 'API for predicting house prices using machine learning models',
                'version': '1.0.0'
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file': 'logs/house_price.log'
            }
        }
    
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config or self._create_default_config()
        except FileNotFoundError:
            print(f"Configuration file not found: {self.config_path}")
            print("Using default configuration...")
            return self._create_default_config()
        except yaml.YAMLError as e:
            print(f"Error parsing configuration file: {e}")
            print("Using default configuration...")
            return self._create_default_config()
    
    def get(self, key: str, default=None):
        """Get configuration value by key (supports nested keys with dot notation)"""
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    @property
    def data_path(self) -> str:
        """Get data path"""
        return self.get('data_path', 'artifacts/train.csv')
    
    @property
    def test_data_path(self) -> str:
        """Get test data path"""
        return self.get('test_data_path', 'artifacts/test.csv')
    
    @property
    def preprocessing_path(self) -> str:
        """Get preprocessing path"""
        return self.get('preprocessing_path', 'models/preprocessing')
    
    @property
    def mlflow_tracking_uri(self) -> str:
        """Get MLflow tracking URI"""
        return self.get('mlflow.tracking_uri', 'sqlite:///mlflow.db')
    
    @property
    def mlflow_experiment_name(self) -> str:
        """Get MLflow experiment name"""
        return self.get('mlflow.experiment_name', 'house_price_prediction')
    
    @property
    def model_params(self) -> Dict[str, Dict]:
        """Get model parameters"""
        return self.get('model_params', {
            'random_forest': {
                'n_estimators': 100,
                'max_depth': 15,
                'min_samples_split': 2,
                'random_state': 42
            }
        })
    
    @property
    def numerical_features(self) -> List[str]:
        """Get numerical features"""
        default_numerical = [
            "LotFrontage", "LotArea", "OverallQual", "OverallCond", 
            "YearBuilt", "YearRemodAdd", "MasVnrArea", "BsmtFinSF1", 
            "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF", "1stFlrSF", 
            "2ndFlrSF", "LowQualFinSF", "GrLivArea", "BsmtFullBath", 
            "BsmtHalfBath", "FullBath", "HalfBath", "BedroomAbvGr", 
            "KitchenAbvGr", "TotRmsAbvGrd", "Fireplaces", "GarageYrBlt", 
            "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF", 
            "EnclosedPorch", "3SsnPorch", "ScreenPorch", "PoolArea", 
            "MiscVal", "MoSold", "YrSold"
        ]
        return self.get('numerical_features', default_numerical)
    
    @property
    def categorical_features(self) -> List[str]:
        """Get categorical features"""
        default_categorical = [
            "MSSubClass", "MSZoning", "Street", "Alley", "LotShape", 
            "LandContour", "Utilities", "LotConfig", "LandSlope", 
            "Neighborhood", "Condition1", "Condition2", "BldgType", 
            "HouseStyle", "RoofStyle", "RoofMatl", "Exterior1st", 
            "Exterior2nd", "MasVnrType", "ExterQual", "ExterCond", 
            "Foundation", "BsmtQual", "BsmtCond", "BsmtExposure", 
            "BsmtFinType1", "BsmtFinType2", "Heating", "HeatingQC", 
            "CentralAir", "Electrical", "KitchenQual", "Functional", 
            "FireplaceQu", "GarageType", "GarageFinish", "GarageQual", 
            "GarageCond", "PavedDrive", "PoolQC", "Fence", 
            "MiscFeature", "SaleType", "SaleCondition"
        ]
        return self.get('categorical_features', default_categorical)
    
    @property
    def logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        default_logging = {
            'level': 'INFO',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'file': 'logs/house_price.log'
        }
        return self.get('logging', default_logging)
    
    @property
    def api_config(self) -> Dict[str, Any]:
        """Get API configuration"""
        default_api = {
            'host': '0.0.0.0',
            'port': 8000,
            'title': 'House Price Prediction API',
            'description': 'API for predicting house prices using machine learning models',
            'version': '1.0.0'
        }
        return self.get('api', default_api)

# Global config instance
config = Config()