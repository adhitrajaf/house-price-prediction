import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from ..utils.logger import default_logger as logger, mlflow_logger
from ..utils.config import config

class DataLoader:
    """Data loading and validation utilities"""
    
    def __init__(self):
        self.data_path = config.data_path
        self.test_data_path = config.test_data_path
    
    def load_data(self, data_path: Optional[str] = None, is_train: bool = True) -> pd.DataFrame:
        """
        Load data from CSV file
        
        Args:
            data_path: Path to data file (optional)
            is_train: Whether loading training data
        
        Returns:
            Loaded DataFrame
        """
        try:
            if data_path is None:
                data_path = self.data_path if is_train else self.test_data_path
            
            logger.info(f"Loading data from: {data_path}")
            
            # Check if file exists
            if not Path(data_path).exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")
            
            # Load data
            df = pd.read_csv(data_path)
            
            # Log data info
            data_info = {
                "shape": df.shape,
                "columns": len(df.columns),
                "memory_usage": f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
            }
            
            if is_train and 'SalePrice' in df.columns:
                data_info.update({
                    "target_mean": f"{df['SalePrice'].mean():.2f}",
                    "target_std": f"{df['SalePrice'].std():.2f}",
                    "target_min": f"{df['SalePrice'].min():.2f}",
                    "target_max": f"{df['SalePrice'].max():.2f}"
                })
            
            mlflow_logger.log_data_info(data_info)
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def load_train_test(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load both training and test datasets
        
        Returns:
            Tuple of (train_df, test_df)
        """
        train_df = self.load_data(is_train=True)
        test_df = self.load_data(is_train=False)
        
        return train_df, test_df
    
    def validate_data(self, df: pd.DataFrame, is_train: bool = True) -> bool:
        """
        Validate loaded data
        
        Args:
            df: DataFrame to validate
            is_train: Whether this is training data
        
        Returns:
            True if data is valid, False otherwise
        """
        try:
            logger.info("Validating data...")
            
            # Basic validation
            if df.empty:
                logger.error("Data is empty")
                return False
            
            # Check for minimum required columns
            required_columns = ['Id']  # Basic requirement
            missing_columns = set(required_columns) - set(df.columns)
            
            if missing_columns:
                logger.error(f"Missing required columns: {missing_columns}")
                return False
            
            # Training data specific validation
            if is_train:
                if 'SalePrice' not in df.columns:
                    logger.error("Training data must contain 'SalePrice' column")
                    return False
                
                # Check for negative prices
                if (df['SalePrice'] <= 0).any():
                    logger.warning("Found non-positive sale prices")
                
                # Check for outliers (extremely high prices)
                price_q99 = df['SalePrice'].quantile(0.99)
                outliers = (df['SalePrice'] > price_q99 * 3).sum()
                if outliers > 0:
                    logger.warning(f"Found {outliers} potential price outliers")
            
            # Check data quality
            missing_data = df.isnull().sum()
            total_missing = missing_data.sum()
            
            if total_missing > 0:
                logger.info(f"Total missing values: {total_missing}")
                high_missing_cols = missing_data[missing_data > len(df) * 0.5]
                if len(high_missing_cols) > 0:
                    logger.warning(f"Columns with >50% missing data: {high_missing_cols.index.tolist()}")
            
            # Check for duplicate rows
            duplicates = df.duplicated().sum()
            if duplicates > 0:
                logger.warning(f"Found {duplicates} duplicate rows")
            
            # Log validation summary
            validation_info = {
                "total_rows": len(df),
                "total_columns": len(df.columns),
                "missing_values": int(total_missing),
                "duplicate_rows": int(duplicates),
                "memory_usage_mb": f"{df.memory_usage(deep=True).sum() / 1024**2:.2f}"
            }
            
            mlflow_logger.log_data_info(validation_info)
            
            logger.info("Data validation completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error during data validation: {str(e)}")
            return False
    
    def get_data_summary(self, df: pd.DataFrame) -> dict:
        """
        Get comprehensive data summary
        
        Args:
            df: DataFrame to analyze
        
        Returns:
            Dictionary containing data summary
        """
        summary = {
            "shape": df.shape,
            "dtypes": df.dtypes.value_counts().to_dict(),
            "missing_values": df.isnull().sum().sum(),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024**2
        }
        
        # Numerical columns summary
        numerical_cols = df.select_dtypes(include=[np.number]).columns
        if len(numerical_cols) > 0:
            summary["numerical_columns"] = len(numerical_cols)
            summary["numerical_stats"] = df[numerical_cols].describe().to_dict()
        
        # Categorical columns summary
        categorical_cols = df.select_dtypes(include=['object']).columns
        if len(categorical_cols) > 0:
            summary["categorical_columns"] = len(categorical_cols)
            summary["categorical_unique_counts"] = df[categorical_cols].nunique().to_dict()
        
        return summary