import os
import sys
from pathlib import Path
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
import numpy as np

# Add src to path for imports
src_path = str(Path(__file__).parent.parent)
sys.path.append(src_path)

from src.data.data_loader import DataLoader
from src.data.data_processor import DataProcessor
from src.models.trainer import ModelTrainer
from src.utils.logger import default_logger as logger, mlflow_logger
from src.utils.config import config

def setup_mlflow():
    """Setup MLflow configuration"""
    try:
        # Set MLflow tracking URI
        mlflow.set_tracking_uri(config.mlflow_tracking_uri)
        
        # Set experiment
        experiment_name = config.mlflow_experiment_name
        try:
            mlflow.create_experiment(experiment_name)
            logger.info(f"Created new experiment: {experiment_name}")
        except Exception:
            logger.info(f"Using existing experiment: {experiment_name}")
        
        mlflow.set_experiment(experiment_name)
        
        logger.info(f"MLflow setup completed. Tracking URI: {mlflow.get_tracking_uri()}")
        logger.info(f"Experiment name: {experiment_name}")
        
        return experiment_name
        
    except Exception as e:
        logger.error(f"Error setting up MLflow: {str(e)}")
        raise

def validate_data_files():
    """Validate that required data files exist"""
    try:
        train_path = Path(config.data_path)
        
        if not train_path.exists():
            error_msg = f"""
            Training data file not found: {train_path}
            
            Please download the House Prices dataset from Kaggle:
            https://www.kaggle.com/c/house-prices-advanced-regression-techniques/data
            
            And place the train.csv file in the artifacts/ directory.
            """
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        logger.info("Data file validation passed")
        return True
        
    except Exception as e:
        logger.error(f"Data validation failed: {str(e)}")
        raise

def run_pipeline():
    """
    Run the complete training pipeline for house price prediction
    """
    try:
        logger.info("="*50)
        logger.info("STARTING HOUSE PRICE PREDICTION PIPELINE")
        logger.info("="*50)
        
        # Validate data files
        validate_data_files()
        
        # Setup MLflow
        experiment_name = setup_mlflow()
        
        # Start MLflow run for the entire pipeline
        with mlflow.start_run(run_name="house_price_pipeline") as parent_run:
            logger.info(f"Started pipeline run with ID: {parent_run.info.run_id}")
            
            # 1. Load Data
            logger.info("\n" + "="*30)
            logger.info("STEP 1: LOADING DATA")
            logger.info("="*30)
            
            data_loader = DataLoader()
            df = data_loader.load_data()
            
            if not data_loader.validate_data(df):
                raise ValueError("Data validation failed")
            
            # Log data information
            mlflow.log_param("data_shape", str(df.shape))
            mlflow.log_param("data_columns", len(df.columns))
            mlflow.log_param("target_mean", df['SalePrice'].mean())
            mlflow.log_param("target_std", df['SalePrice'].std())
            
            # 2. Preprocessing
            logger.info("\n" + "="*30)
            logger.info("STEP 2: PREPROCESSING DATA")
            logger.info("="*30)
            
            preprocessor = DataProcessor()
            X, y = preprocessor.fit_transform(df)
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Log preprocessing information
            mlflow.log_param("train_size", X_train.shape[0])
            mlflow.log_param("test_size", X_test.shape[0])
            mlflow.log_param("n_features", X_train.shape[1])
            mlflow.log_param("preprocessing_method", "standardscaler_onehot")
            mlflow.log_param("target_transformation", "log1p_standardized")
            
            # Save preprocessors
            preprocessor.save_preprocessors()
            
            # Log preprocessing info
            preprocessing_info = preprocessor.get_preprocessing_info()
            for key, value in preprocessing_info.items():
                if isinstance(value, (int, float, str)):
                    mlflow.log_param(f"preprocessing_{key}", value)
            
            # 3. Model Training and Evaluation
            logger.info("\n" + "="*30)
            logger.info("STEP 3: TRAINING MODELS")
            logger.info("="*30)
            
            trainer = ModelTrainer(experiment_name)
            
            # Train all models (creates nested runs)
            results = trainer.train_all_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                feature_names=preprocessor.feature_names
            )
            
            # 4. Model Comparison and Selection
            logger.info("\n" + "="*30)
            logger.info("STEP 4: MODEL COMPARISON")
            logger.info("="*30)
            
            # Get best model
            best_model_info = trainer.get_best_model()
            
            if best_model_info:
                best_model_name = best_model_info['model'].model_type
                best_metrics = best_model_info['metrics']
                
                logger.info(f"Best model: {best_model_name}")
                logger.info("Best model metrics:")
                for metric, value in best_metrics.items():
                    logger.info(f"  {metric}: {value:.4f}")
                
                # Log best model info to parent run
                mlflow.log_params({
                    "best_model_type": best_model_name,
                    "best_model_run_id": best_model_info['run_id']
                })
                
                # Log best model metrics to parent run
                for metric_name, value in best_metrics.items():
                    mlflow.log_metric(f"best_{metric_name}", value)
                
                # 5. Save Models
                logger.info("\n" + "="*30)
                logger.info("STEP 5: SAVING MODELS")
                logger.info("="*30)
                
                trainer.save_models()
                
                # Create ensemble model
                try:
                    logger.info("Creating ensemble model...")
                    ensemble = trainer.create_ensemble()
                    
                    # Evaluate ensemble (if fitted models exist)
                    if len(trainer.models) > 1:
                        ensemble.fit(X_train, y_train)  # Ensemble is already "fitted" but this validates
                        ensemble_metrics = ensemble.evaluate(X_test, y_test)
                        
                        logger.info("Ensemble performance:")
                        for metric, value in ensemble_metrics['ensemble'].items():
                            logger.info(f"  {metric}: {value:.4f}")
                            mlflow.log_metric(f"ensemble_{metric}", value)
                
                except Exception as e:
                    logger.warning(f"Could not create ensemble: {str(e)}")
                
                # 6. Generate Final Report
                logger.info("\n" + "="*30)
                logger.info("STEP 6: FINAL REPORT")
                logger.info("="*30)
                
                # Create summary report
                generate_pipeline_report(trainer, preprocessor, df)
                
                logger.info("\n" + "="*50)
                logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
                logger.info("="*50)
                logger.info(f"Best model: {best_model_name}")
                logger.info(f"Test RMSE: {best_metrics.get('test_rmse', 'N/A'):.4f}")
                logger.info(f"Test R²: {best_metrics.get('test_r2', 'N/A'):.4f}")
                logger.info(f"Models saved to: models/trained/")
                logger.info(f"MLflow experiment: {experiment_name}")
                logger.info("="*50)
                
            else:
                logger.error("No models were successfully trained")
                return False
        
        return True
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        mlflow_logger.log_error("PipelineError", str(e), {"stage": "pipeline_execution"})
        raise

def generate_pipeline_report(trainer: ModelTrainer, preprocessor: DataProcessor, original_data):
    """Generate comprehensive pipeline report"""
    try:
        logger.info("Generating pipeline report...")
        
        # Model comparison
        models_info = trainer.get_all_models()
        
        logger.info("\n=== MODEL COMPARISON REPORT ===")
        logger.info(f"{'Model':<20} {'Test RMSE':<12} {'Test MAE':<12} {'Test R²':<12}")
        logger.info("-" * 60)
        
        for model_name, model_info in models_info.items():
            metrics = model_info['metrics']
            rmse = metrics.get('test_rmse', 0)
            mae = metrics.get('test_mae', 0)
            r2 = metrics.get('test_r2', 0)
            logger.info(f"{model_name:<20} {rmse:<12.4f} {mae:<12.4f} {r2:<12.4f}")
        
        # Data summary
        logger.info("\n=== DATA SUMMARY ===")
        logger.info(f"Total samples: {len(original_data)}")
        logger.info(f"Features used: {len(preprocessor.numerical_features) + len(preprocessor.categorical_features)}")
        logger.info(f"Numerical features: {len(preprocessor.numerical_features)}")
        logger.info(f"Categorical features: {len(preprocessor.categorical_features)}")
        
        # Target statistics
        logger.info(f"Price range: ${original_data['SalePrice'].min():,.0f} - ${original_data['SalePrice'].max():,.0f}")
        logger.info(f"Price mean: ${original_data['SalePrice'].mean():,.0f}")
        logger.info(f"Price median: ${original_data['SalePrice'].median():,.0f}")
        
        # Feature importance (from best model)
        best_model_info = trainer.get_best_model()
        if best_model_info and preprocessor.feature_names:
            feature_importance = best_model_info['model'].get_feature_importance(preprocessor.feature_names)
            if feature_importance:
                logger.info("\n=== TOP 10 MOST IMPORTANT FEATURES ===")
                for i, (feature, importance) in enumerate(list(feature_importance.items())[:10], 1):
                    logger.info(f"{i:2d}. {feature:<30} {importance:.4f}")
        
        logger.info("Pipeline report generated successfully")
        
    except Exception as e:
        logger.error(f"Error generating pipeline report: {str(e)}")

def main():
    """Main function to run the pipeline"""
    try:
        # Create necessary directories
        directories = ["logs", "models", "models/trained", "models/preprocessing", "artifacts"]
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)
        
        # Check if MLflow database should be reset
        reset_mlflow = os.getenv("RESET_MLFLOW", "false").lower() == "true"
        if reset_mlflow:
            mlflow_db = Path("mlflow.db")
            if mlflow_db.exists():
                mlflow_db.unlink()
                logger.info("Deleted existing MLflow database")
        
        # Run pipeline
        success = run_pipeline()
        
        if success:
            logger.info("Pipeline completed successfully!")
            
            # Instructions for next steps
            logger.info("\n" + "="*50)
            logger.info("NEXT STEPS:")
            logger.info("="*50)
            logger.info("1. Start the API server:")
            logger.info("   python -m src.api.main")
            logger.info("   or")
            logger.info("   uvicorn src.api.main:app --reload")
            logger.info("")
            logger.info("2. View MLflow UI:")
            logger.info("   mlflow ui")
            logger.info("   Then open: http://localhost:5000")
            logger.info("")
            logger.info("3. Test the API:")
            logger.info("   curl -X POST http://localhost:8000/predict \\")
            logger.info("     -H 'Content-Type: application/json' \\")
            logger.info("     -d @sample_request.json")
            logger.info("="*50)
            
            return 0
        else:
            logger.error("Pipeline failed!")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        return 1

if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)