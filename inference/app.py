"""
Inference service with REST API and Prometheus metrics.
Loads model from MLflow Model Registry.
"""
from flask import Flask, request, jsonify
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import os
import logging
from prometheus_client import Counter, Histogram, Gauge, generate_latest, REGISTRY
from prometheus_client.exposition import CONTENT_TYPE_LATEST
import time
from drift_detector import DriftDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Prometheus metrics
REQUEST_COUNT = Counter(
    'inference_requests_total',
    'Total number of inference requests',
    ['method', 'status']
)

REQUEST_LATENCY = Histogram(
    'inference_request_duration_seconds',
    'Inference request latency',
    ['method']
)

PREDICTION_LATENCY = Histogram(
    'inference_prediction_duration_seconds',
    'Model prediction latency'
)

ERROR_COUNT = Counter(
    'inference_errors_total',
    'Total number of inference errors',
    ['error_type']
)

DRIFT_DETECTED = Gauge(
    'data_drift_detected',
    'Data drift detection flag (1 if drift detected, 0 otherwise)'
)

# Model loading
MODEL_NAME = os.getenv("MODEL_NAME", "iris-classifier")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
STAGE = os.getenv("MODEL_STAGE", "Production")

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

model = None
model_version = None
drift_detector = None


def load_model():
    """Load model from MLflow Model Registry."""
    global model, model_version, drift_detector
    
    try:
        client = mlflow.tracking.MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)
        
        # Get latest version in specified stage
        latest_version = client.get_latest_versions(MODEL_NAME, stages=[STAGE])
        
        if not latest_version:
            logger.warning(f"No model found in {STAGE} stage, trying latest version")
            latest_version = client.get_latest_versions(MODEL_NAME)
        
        if not latest_version:
            raise ValueError(f"No model found for {MODEL_NAME}")
        
        version = latest_version[0]
        model_version = version.version
        
        model_uri = f"models:/{MODEL_NAME}/{STAGE}"
        logger.info(f"Loading model {MODEL_NAME} version {model_version} from {model_uri}")
        
        model = mlflow.sklearn.load_model(model_uri)
        logger.info(f"Model loaded successfully. Version: {model_version}")
        
        # Initialize drift detector with training stats (simplified - in production, load from MLflow)
        # For now, using example iris dataset statistics
        training_stats = {
            "sepal_length": {"mean": 5.84, "std": 0.83},
            "sepal_width": {"mean": 3.05, "std": 0.43},
            "petal_length": {"mean": 3.76, "std": 1.76},
            "petal_width": {"mean": 1.20, "std": 0.76}
        }
        drift_detector = DriftDetector(training_stats, window_size=1000, threshold=3.0)
        logger.info("Drift detector initialized")
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        raise


# Load model at startup
try:
    load_model()
except Exception as e:
    logger.error(f"Initial model load failed: {e}")


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    if model is None:
        return jsonify({"status": "unhealthy", "reason": "model not loaded"}), 503
    
    return jsonify({
        "status": "healthy",
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "stage": STAGE
    })


@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint."""
    start_time = time.time()
    
    try:
        # Validate request
        if not request.is_json:
            REQUEST_COUNT.labels(method='predict', status='400').inc()
            ERROR_COUNT.labels(error_type='invalid_request').inc()
            return jsonify({"error": "Content-Type must be application/json"}), 400
        
        data = request.get_json()
        
        # Validate input format
        if 'features' not in data:
            REQUEST_COUNT.labels(method='predict', status='400').inc()
            ERROR_COUNT.labels(error_type='missing_features').inc()
            return jsonify({"error": "Missing 'features' key in request"}), 400
        
        features = data['features']
        
        # Validate feature format
        if not isinstance(features, list):
            REQUEST_COUNT.labels(method='predict', status='400').inc()
            ERROR_COUNT.labels(error_type='invalid_features').inc()
            return jsonify({"error": "Features must be a list"}), 400
        
        # Check if model is loaded
        if model is None:
            REQUEST_COUNT.labels(method='predict', status='503').inc()
            ERROR_COUNT.labels(error_type='model_not_loaded').inc()
            return jsonify({"error": "Model not loaded"}), 503
        
        # Prepare input data
        feature_columns = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        
        if len(features) != len(feature_columns):
            REQUEST_COUNT.labels(method='predict', status='400').inc()
            ERROR_COUNT.labels(error_type='feature_count_mismatch').inc()
            return jsonify({
                "error": f"Expected {len(feature_columns)} features, got {len(features)}"
            }), 400
        
        # Convert to DataFrame
        input_df = pd.DataFrame([features], columns=feature_columns)
        
        # Check for drift (add sample to detector)
        if drift_detector:
            drift_detector.add_sample(features)
            drift_result = drift_detector.detect_drift()
            if drift_result.get("drift_detected", False):
                DRIFT_DETECTED.set(1)
                logger.warning(f"Data drift detected: {drift_result}")
            else:
                DRIFT_DETECTED.set(0)
        
        # Make prediction
        pred_start = time.time()
        prediction = model.predict(input_df)[0]
        prediction_proba = model.predict_proba(input_df)[0]
        pred_latency = time.time() - pred_start
        
        PREDICTION_LATENCY.observe(pred_latency)
        
        # Map prediction back to class name
        class_names = ["setosa", "versicolor", "virginica"]
        predicted_class = class_names[prediction] if prediction < len(class_names) else f"class_{prediction}"
        
        # Calculate request latency
        request_latency = time.time() - start_time
        REQUEST_LATENCY.labels(method='predict').observe(request_latency)
        
        # Success response
        REQUEST_COUNT.labels(method='predict', status='200').inc()
        
        response = {
            "prediction": predicted_class,
            "prediction_proba": {
                class_names[i]: float(prob) 
                for i, prob in enumerate(prediction_proba) 
                if i < len(class_names)
            },
            "model_version": model_version,
            "latency_seconds": request_latency
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        REQUEST_COUNT.labels(method='predict', status='500').inc()
        ERROR_COUNT.labels(error_type='prediction_error').inc()
        return jsonify({"error": str(e)}), 500


@app.route('/metrics', methods=['GET'])
def metrics():
    """Prometheus metrics endpoint."""
    return generate_latest(REGISTRY), 200, {'Content-Type': CONTENT_TYPE_LATEST}


@app.route('/reload-model', methods=['POST'])
def reload_model():
    """Reload model from registry (for rollback scenarios)."""
    try:
        load_model()
        return jsonify({
            "status": "success",
            "message": f"Model reloaded. Version: {model_version}"
        }), 200
    except Exception as e:
        logger.error(f"Model reload failed: {e}", exc_info=True)
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    port = int(os.getenv("PORT", 8000))
    app.run(host='0.0.0.0', port=port, debug=False)

