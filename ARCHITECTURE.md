# Architecture Overview

## System Architecture

```
┌─────────────────┐
│   CSV Data      │
│   (Ingestion)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Airflow DAG   │
│  - Data Check   │
│  - Validation   │
│  - Training     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│  MLflow Server  │◄─────┤  Model Registry  │
│  - Tracking     │      │  - Versions      │
│  - Experiments  │      │  - Stages        │
└────────┬────────┘      └──────────────────┘
         │
         │ (Model Promotion)
         ▼
┌─────────────────┐
│ Kubernetes      │
│ - Deployment    │
│ - Service       │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────────┐
│ Inference API   │──────┤  Prometheus      │
│ - Flask/FastAPI │      │  - Metrics       │
│ - Model Loading │      │  - Scraping      │
│ - Drift Detect  │      └────────┬─────────┘
└─────────────────┘               │
                                  ▼
                         ┌──────────────────┐
                         │  Grafana         │
                         │  - Dashboards    │
                         │  - Alerts        │
                         └──────────────────┘
```

## Component Details

### 1. Data Pipeline (Airflow)

**Purpose**: Orchestrate data ingestion, validation, and model training

**Components**:
- **check_data**: Monitors data directory for new CSV files
- **validate_data**: Runs data quality checks (schema, nulls, duplicates, statistics)
- **train_model**: Trains model using MLflow for tracking

**Schedule**: Daily execution (configurable)

### 2. Model Training (MLflow)

**Purpose**: Track experiments and manage model versions

**Features**:
- Automatic experiment tracking
- Model versioning
- Artifact storage
- Model registry with stages (None → Staging → Production)

**Integration**: Training scripts log parameters, metrics, and artifacts

### 3. CI/CD Pipeline (GitHub Actions)

**Purpose**: Automate testing and deployment

**Stages**:
1. **Test**: Run unit tests and linting
2. **Build**: Create Docker image for inference service
3. **Deploy**: Update Kubernetes deployment (main branch only)

**Triggers**: Push to main/develop branches, pull requests

### 4. Inference Service

**Purpose**: Serve model predictions via REST API

**Features**:
- Loads model from MLflow Model Registry (Production stage)
- REST API endpoints (`/predict`, `/health`, `/metrics`)
- Prometheus metrics export
- Data drift detection
- Model reload capability

**Endpoints**:
- `POST /predict`: Make predictions
- `GET /health`: Health check
- `GET /metrics`: Prometheus metrics
- `POST /reload-model`: Reload model from registry

### 5. Monitoring Stack

**Prometheus**:
- Scrapes metrics from inference service
- Stores time-series data
- Query interface for metrics

**Grafana**:
- Visualizes metrics in dashboards
- Configurable alerts
- Panels for:
  - Request rate and latency
  - Error rates
  - Throughput
  - Data drift detection

### 6. Rollback Mechanism

**Purpose**: Safely revert to previous model versions

**Process**:
1. Identify current Production model version
2. Archive current Production version
3. Promote previous version to Production
4. Reload model in inference service (via API or restart)

## Data Flow

### Training Flow
1. CSV file placed in `data/` directory
2. Airflow DAG detects new data
3. Data validation runs (schema, quality checks)
4. If valid, training script executes
5. Model trained and logged to MLflow
6. Model version registered in Model Registry
7. Manual promotion to Production stage

### Inference Flow
1. Client sends POST request to `/predict`
2. Request validated (format, feature count)
3. Data drift check (compares with training stats)
4. Model makes prediction
5. Metrics recorded (latency, errors)
6. Response returned with prediction and metadata

### Monitoring Flow
1. Inference service exports metrics to `/metrics`
2. Prometheus scrapes metrics endpoint
3. Grafana queries Prometheus
4. Dashboards display real-time metrics
5. Alerts triggered on thresholds

## Security Considerations

1. **Model Registry Access**: MLflow should be secured (authentication, network policies)
2. **API Security**: Add authentication/authorization for production
3. **Kubernetes Secrets**: Store sensitive configs (MLflow credentials, API keys)
4. **Network Policies**: Restrict pod-to-pod communication
5. **Image Scanning**: Scan Docker images for vulnerabilities in CI/CD

## Scalability

### Horizontal Scaling
- Inference service: Kubernetes HPA (Horizontal Pod Autoscaler)
- Airflow: Multiple workers for parallel task execution
- MLflow: Backend storage (PostgreSQL) can scale

### Performance Optimization
- Model caching in inference service
- Batch predictions endpoint (future enhancement)
- Async processing for drift detection (future enhancement)

## Extensibility

### Adding New Models
1. Update training script for new model type
2. Modify validation for new data schema
3. Update inference service input/output handling
4. Add new metrics to Prometheus

### Adding New Monitoring
1. Define new Prometheus metrics in inference service
2. Add Grafana panels for new metrics
3. Configure alerts for new thresholds

### Adding New Stages
1. Extend MLflow model stages (e.g., "Canary")
2. Update rollback script for new stage logic
3. Add promotion workflow in CI/CD

