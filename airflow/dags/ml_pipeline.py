"""
Airflow DAG for MLOps pipeline.
Handles data ingestion, validation, and model training.
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.utils.dates import days_ago
import os
import logging

logger = logging.getLogger(__name__)

# Default arguments
default_args = {
    'owner': 'mlops',
    'depends_on_past': False,
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

# DAG definition
dag = DAG(
    'mlops_pipeline',
    default_args=default_args,
    description='End-to-end MLOps pipeline for data ingestion, validation, and training',
    schedule_interval=timedelta(days=1),  # Daily schedule
    start_date=days_ago(1),
    catchup=False,
    tags=['mlops', 'ml', 'training'],
)


def check_data_exists(**context):
    """Check if new data file exists."""
    data_dir = "/opt/airflow/data"
    data_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
    
    if not data_files:
        logger.warning("No CSV files found in data directory")
        return None
    
    # Get the most recent file
    latest_file = max(data_files, key=lambda f: os.path.getmtime(os.path.join(data_dir, f)))
    file_path = os.path.join(data_dir, latest_file)
    
    logger.info(f"Found data file: {file_path}")
    return file_path


def validate_data_task(**context):
    """Run data validation."""
    ti = context['ti']
    data_path = ti.xcom_pull(task_ids='check_data')
    
    if not data_path:
        raise ValueError("No data file found")
    
    # Run validation script
    import subprocess
    result = subprocess.run(
        ['python', '/opt/airflow/training/validate_data.py', data_path],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"Validation failed: {result.stderr}")
        raise ValueError(f"Data validation failed: {result.stderr}")
    
    logger.info(f"Validation passed: {result.stdout}")
    return data_path


def train_model_task(**context):
    """Train model with MLflow tracking."""
    ti = context['ti']
    data_path = ti.xcom_pull(task_ids='validate_data')
    
    if not data_path:
        raise ValueError("No validated data path available")
    
    # Set MLflow tracking URI
    os.environ['MLFLOW_TRACKING_URI'] = os.getenv('MLFLOW_TRACKING_URI', 'http://mlflow:5000')
    
    # Run training script
    import subprocess
    result = subprocess.run(
        [
            'python', 
            '/opt/airflow/training/train.py', 
            data_path,
            'iris-classifier',
            'iris-classification'
        ],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        logger.error(f"Training failed: {result.stderr}")
        raise ValueError(f"Model training failed: {result.stderr}")
    
    logger.info(f"Training completed: {result.stdout}")
    return result.stdout


# Task definitions
check_data = PythonOperator(
    task_id='check_data',
    python_callable=check_data_exists,
    dag=dag,
)

validate_data = PythonOperator(
    task_id='validate_data',
    python_callable=validate_data_task,
    dag=dag,
)

train_model = PythonOperator(
    task_id='train_model',
    python_callable=train_model_task,
    dag=dag,
)

# Set task dependencies
check_data >> validate_data >> train_model

