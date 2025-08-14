import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from ..utils.logger import default_logger as logger, mlflow_logger
from ..utils.config import config

class DataProcessor:
    """Data preprocessing pipeline for house price prediction"""
    
    def __init__(self):
        self.config = config
        self.numerical_features = self.config.numerical_features
        self.categorical_features = self.config.categorical_features
        self.preprocessing_path = Path(self.config.preprocessing_path)
        
        # Initialize preprocessors
        self.preprocessor = None
        self.target_transformer = None
        self.feature_names = None
        
        # Ensure preprocessing directory exists
        self.preprocessing_path.mkdir(parents=True, exist_ok=True)
    
    def create_preprocessing_pipeline(self) -> ColumnTransformer:
        """
        Create preprocessing pipeline for features
        
        Returns:
            ColumnTransformer pipeline
        """
        try:
            # Numerical preprocessing pipeline
            numerical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            
            # Categorical preprocessing pipeline  
            categorical_pipeline = Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
            ])
            
            # Combine preprocessing steps
            preprocessor = ColumnTransformer([
                ('numerical', numerical_pipeline, self.numerical_features),
                ('categorical', categorical_pipeline, self.categorical_features)
            ], remainder='drop')
            
            logger.info("Preprocessing pipeline created successfully")
            
            return preprocessor
            
        except Exception as e:
            logger.error(f"Error creating preprocessing pipeline: {str(e)}")
            raise
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit preprocessing pipeline and transform data
        
        Args:
            df: Input DataFrame
        
        Returns:
            Tuple of (X_transformed, y)
        """
        try:
            mlflow_logger.log_preprocessing_step("Starting data preprocessing")
            
            # Separate features and target
            if 'SalePrice' not in df.columns:
                raise ValueError("Target variable 'SalePrice' not found in data")
            
            # Handle missing values in target
            df = df.dropna(subset=['SalePrice'])
            
            X = df.drop(['SalePrice', 'Id'], axis=1, errors='ignore')
            y = df['SalePrice'].values
            
            # Filter features that exist in the data
            available_numerical = [col for col in self.numerical_features if col in X.columns]
            available_categorical = [col for col in self.categorical_features if col in X.columns]
            
            # Update feature lists
            self.numerical_features = available_numerical
            self.categorical_features = available_categorical
            
            mlflow_logger.log_preprocessing_step("Feature selection", {
                "numerical_features": len(self.numerical_features),
                "categorical_features": len(self.categorical_features),
                "total_features": len(self.numerical_features) + len(self.categorical_features)
            })
            
            # Create and fit preprocessor
            self.preprocessor = self.create_preprocessing_pipeline()
            
            # Transform features
            X_transformed = self.preprocessor.fit_transform(X)
            
            # Get feature names after preprocessing
            self._get_feature_names()
            
            # Apply target transformation (log transform for house prices)
            self.target_transformer = StandardScaler()
            y_log = np.log1p(y)  # log1p to handle zeros if any
            y_transformed = self.target_transformer.fit_transform(y_log.reshape(-1, 1)).flatten()
            
            mlflow_logger.log_preprocessing_step("Data transformation completed", {
                "input_shape": X.shape,
                "output_shape": X_transformed.shape,
                "target_shape": y_transformed.shape,
                "features_after_encoding": X_transformed.shape[1]
            })
            
            logger.info(f"Data preprocessing completed. Shape: {X_transformed.shape}")
            
            return X_transformed, y_transformed
            
        except Exception as e:
            logger.error(f"Error in fit_transform: {str(e)}")
            raise
    
    def transform(self, df: pd.DataFrame, include_target: bool = False) -> np.ndarray:
        """
        Transform new data using fitted preprocessor
        
        Args:
            df: Input DataFrame
            include_target: Whether to transform target variable
        
        Returns:
            Transformed features array
        """
        try:
            if self.preprocessor is None:
                raise ValueError("Preprocessor not fitted. Call fit_transform first.")
            
            # Prepare features
            X = df.drop(['SalePrice', 'Id'], axis=1, errors='ignore')
            
            # Transform features
            X_transformed = self.preprocessor.transform(X)
            
            if include_target and 'SalePrice' in df.columns:
                y = df['SalePrice'].values
                y_log = np.log1p(y)
                y_transformed = self.target_transformer.transform(y_log.reshape(-1, 1)).flatten()
                return X_transformed, y_transformed
            
            return X_transformed
            
        except Exception as e:
            logger.error(f"Error in transform: {str(e)}")
            raise
    
    def inverse_transform_target(self, y_transformed: np.ndarray) -> np.ndarray:
        """
        Inverse transform target variable
        
        Args:
            y_transformed: Transformed target values
        
        Returns:
            Original scale target values
        """
        try:
            if self.target_transformer is None:
                raise ValueError("Target transformer not fitted")
            
            # Inverse transform
            y_log = self.target_transformer.inverse_transform(y_transformed.reshape(-1, 1)).flatten()
            y_original = np.expm1(y_log)  # expm1 is inverse of log1p
            
            return y_original
            
        except Exception as e:
            logger.error(f"Error in inverse_transform_target: {str(e)}")
            raise
    
    def _get_feature_names(self):
        """Get feature names after preprocessing"""
        try:
            feature_names = []
            
            # Numerical features
            feature_names.extend(self.numerical_features)
            
            # Categorical features (one-hot encoded)
            if len(self.categorical_features) > 0:
                # Get categories from one-hot encoder
                categorical_transformer = self.preprocessor.named_transformers_['categorical']
                onehot_encoder = categorical_transformer.named_steps['onehot']
                
                for i, feature in enumerate(self.categorical_features):
                    categories = onehot_encoder.categories_[i]
                    for category in categories:
                        feature_names.append(f"{feature}_{category}")
            
            self.feature_names = feature_names
            logger.info(f"Feature names generated: {len(self.feature_names)} features")
            
        except Exception as e:
            logger.warning(f"Could not generate feature names: {str(e)}")
            self.feature_names = [f"feature_{i}" for i in range(len(self.numerical_features) + len(self.categorical_features))]
    
    def save_preprocessors(self):
        """Save fitted preprocessors to disk"""
        try:
            # Save main preprocessor
            preprocessor_path = self.preprocessing_path / "preprocessor.pkl"
            joblib.dump(self.preprocessor, preprocessor_path)
            
            # Save target transformer
            target_transformer_path = self.preprocessing_path / "target_transformer.pkl"
            joblib.dump(self.target_transformer, target_transformer_path)
            
            # Save feature names
            feature_names_path = self.preprocessing_path / "feature_names.pkl"
            joblib.dump(self.feature_names, feature_names_path)
            
            # Save feature lists
            config_path = self.preprocessing_path / "feature_config.pkl"
            feature_config = {
                'numerical_features': self.numerical_features,
                'categorical_features': self.categorical_features
            }
            joblib.dump(feature_config, config_path)
            
            logger.info(f"Preprocessors saved to {self.preprocessing_path}")
            
        except Exception as e:
            logger.error(f"Error saving preprocessors: {str(e)}")
            raise
    
    def load_preprocessors(self):
        """Load fitted preprocessors from disk"""
        try:
            # Load main preprocessor
            preprocessor_path = self.preprocessing_path / "preprocessor.pkl"
            if not preprocessor_path.exists():
                raise FileNotFoundError(f"Preprocessor not found: {preprocessor_path}")
            
            self.preprocessor = joblib.load(preprocessor_path)
            
            # Load target transformer
            target_transformer_path = self.preprocessing_path / "target_transformer.pkl"
            if target_transformer_path.exists():
                self.target_transformer = joblib.load(target_transformer_path)
            
            # Load feature names
            feature_names_path = self.preprocessing_path / "feature_names.pkl"
            if feature_names_path.exists():
                self.feature_names = joblib.load(feature_names_path)
            
            # Load feature config
            config_path = self.preprocessing_path / "feature_config.pkl"
            if config_path.exists():
                feature_config = joblib.load(config_path)
                self.numerical_features = feature_config['numerical_features']
                self.categorical_features = feature_config['categorical_features']
            
            logger.info("Preprocessors loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading preprocessors: {str(e)}")
            raise
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """Get information about preprocessing pipeline"""
        if self.preprocessor is None:
            return {"status": "not_fitted"}
        
        info = {
            "status": "fitted",
            "numerical_features": len(self.numerical_features),
            "categorical_features": len(self.categorical_features),
            "total_input_features": len(self.numerical_features) + len(self.categorical_features),
            "total_output_features": len(self.feature_names) if self.feature_names else "unknown",
            "feature_names": self.feature_names,
            "numerical_feature_list": self.numerical_features,
            "categorical_feature_list": self.categorical_features
        }
        
        return info