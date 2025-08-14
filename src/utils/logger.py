import logging
import os
from pathlib import Path
from typing import Optional
from .config import config

def setup_logger(
    name: str = __name__,
    log_file: Optional[str] = None,
    level: str = "INFO",
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Setup structured logger for the application
    
    Args:
        name: Logger name
        log_file: Path to log file
        level: Logging level
        format_string: Custom format string
    
    Returns:
        Configured logger instance
    """
    
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper()))
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Get format from config or use default
    if format_string is None:
        format_string = config.get('logging.format', 
                                   '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Create formatter
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file:
        # Create logs directory if it doesn't exist
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(getattr(logging, level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

# Create default logger instance
default_logger = setup_logger(
    name="house_price_prediction",
    log_file=config.get('logging.file', "logs/house_price.log"),
    level=config.get('logging.level', "INFO")
)

class MLflowLogger:
    """Custom logger for MLflow integration"""
    
    def __init__(self, logger: logging.Logger):
        self.logger = logger
    
    def log_data_info(self, data_info: dict):
        """Log data information"""
        self.logger.info("=== Data Information ===")
        for key, value in data_info.items():
            self.logger.info(f"{key}: {value}")
    
    def log_preprocessing_step(self, step: str, details: dict = None):
        """Log preprocessing steps"""
        self.logger.info(f"=== Preprocessing Step: {step} ===")
        if details:
            for key, value in details.items():
                self.logger.info(f"{key}: {value}")
    
    def log_model_training(self, model_name: str, params: dict):
        """Log model training start"""
        self.logger.info(f"=== Training Model: {model_name} ===")
        self.logger.info(f"Parameters: {params}")
    
    def log_model_metrics(self, model_name: str, metrics: dict):
        """Log model evaluation metrics"""
        self.logger.info(f"=== Model {model_name} Results ===")
        for metric_name, value in metrics.items():
            if isinstance(value, float):
                self.logger.info(f"{metric_name}: {value:.4f}")
            else:
                self.logger.info(f"{metric_name}: {value}")
    
    def log_prediction_request(self, features: dict, prediction: float):
        """Log prediction requests"""
        self.logger.info(f"=== Prediction Request ===")
        self.logger.info(f"Features: {features}")
        self.logger.info(f"Prediction: {prediction:.2f}")
    
    def log_system_metrics(self, metrics: dict):
        """Log system performance metrics"""
        self.logger.info("=== System Metrics ===")
        for key, value in metrics.items():
            self.logger.info(f"{key}: {value}")
    
    def log_error(self, error_type: str, error_message: str, context: dict = None):
        """Log errors with context"""
        self.logger.error(f"=== Error: {error_type} ===")
        self.logger.error(f"Message: {error_message}")
        if context:
            self.logger.error(f"Context: {context}")

# Create MLflow logger instance
mlflow_logger = MLflowLogger(default_logger)