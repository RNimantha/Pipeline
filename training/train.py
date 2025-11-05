"""
Model training script with MLflow integration.
Trains a model and logs to MLflow for experiment tracking.
"""
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import sys
import json
import logging
from pathlib import Path
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set MLflow tracking URI
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def train_model(data_path: str, model_name: str = "iris-classifier", experiment_name: str = "iris-classification"):
    """
    Train a model and log to MLflow.
    
    Args:
        data_path: Path to training CSV file
        model_name: Name for model in MLflow registry
        experiment_name: MLflow experiment name
    """
    try:
        # Set or create experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(f"Created experiment: {experiment_name}")
        else:
            experiment_id = experiment.experiment_id
        
        mlflow.set_experiment(experiment_name)
        
        # Load data
        logger.info(f"Loading data from {data_path}")
        df = pd.read_csv(data_path)
        
        # Prepare features and target
        feature_columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        X = df[feature_columns]
        y = df["species"]
        
        # Encode target
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
        
        logger.info(f"Training set size: {X_train.shape}, Test set size: {X_test.shape}")
        
        # Start MLflow run
        with mlflow.start_run():
            # Log parameters
            n_estimators = 100
            max_depth = 10
            random_state = 42
            
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_param("random_state", random_state)
            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("test_size", len(X_test))
            
            # Log data version (simple hash)
            import hashlib
            data_hash = hashlib.md5(df.to_string().encode()).hexdigest()
            mlflow.log_param("data_hash", data_hash)
            
            # Train model
            logger.info("Training Random Forest model...")
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=random_state,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            # Log metrics
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("train_samples", len(X_train))
            mlflow.log_metric("test_samples", len(X_test))
            
            # Log classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            for metric, value in report.items():
                if isinstance(value, dict):
                    for sub_metric, sub_value in value.items():
                        mlflow.log_metric(f"{metric}_{sub_metric}", sub_value)
                else:
                    mlflow.log_metric(f"report_{metric}", value)
            
            # Log confusion matrix as artifact
            cm = confusion_matrix(y_test, y_pred)
            cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
            cm_path = "/tmp/confusion_matrix.csv"
            cm_df.to_csv(cm_path)
            mlflow.log_artifact(cm_path, "confusion_matrix")
            
            # Log model
            mlflow.sklearn.log_model(
                model,
                "model",
                registered_model_name=model_name,
                signature=mlflow.models.infer_signature(X_train, y_train)
            )
            
            logger.info(f"Model training completed. Accuracy: {accuracy:.4f}")
            logger.info(f"Run ID: {mlflow.active_run().info.run_id}")
            
            return {
                "run_id": mlflow.active_run().info.run_id,
                "accuracy": accuracy,
                "model_name": model_name
            }
    
    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python train.py <data_path> [model_name] [experiment_name]")
        sys.exit(1)
    
    data_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "iris-classifier"
    experiment_name = sys.argv[3] if len(sys.argv) > 3 else "iris-classification"
    
    try:
        result = train_model(data_path, model_name, experiment_name)
        print(json.dumps(result, indent=2))
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

