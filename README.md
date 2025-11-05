# End-to-End MLOps Pipeline

A comprehensive MLOps pipeline that automates data ingestion, validation, model training, packaging, deployment, monitoring, and rollback.

## Architecture Overview

- **Orchestration**: Apache Airflow for batch pipeline management
- **Model Management**: MLflow for experiment tracking and model registry
- **CI/CD**: GitHub Actions for automated testing and Docker image builds
- **Deployment**: Kubernetes for inference service deployment
- **Monitoring**: Prometheus for metrics collection, Grafana for visualization
- **API**: REST API for model inference

## Project Structure

```
Pipeline/
├── airflow/
│   ├── dags/
│   │   └── ml_pipeline.py          # Main Airflow DAG
│   └── requirements.txt
├── training/
│   ├── train.py                    # Training script with MLflow
│   ├── validate_data.py            # Data validation
│   └── requirements.txt
├── inference/
│   ├── app.py                      # Flask/FastAPI inference service
│   ├── Dockerfile
│   └── requirements.txt
├── kubernetes/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── configmap.yaml
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/
│       └── dashboard.json
├── scripts/
│   └── rollback.py                 # Model rollback script
├── .github/
│   └── workflows/
│       └── ci-cd.yml               # GitHub Actions workflow
├── docker-compose.yml              # Local development setup
└── requirements.txt                # Root requirements

```

## Features

1. **Automated Data Pipeline**: Airflow DAG handles CSV ingestion, validation, and triggers training
2. **Model Training**: MLflow tracks experiments and manages model versions
3. **Model Registry**: Centralized model storage with production/staging promotion
4. **CI/CD Pipeline**: Automated testing and Docker image builds on git commits
5. **Kubernetes Deployment**: Scalable inference service deployment
6. **Monitoring**: Real-time metrics (latency, throughput, error rates, drift detection)
7. **Rollback**: Safe rollback to previous model versions on alerts

## Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.11+ (for local development)
- Kubernetes cluster (for production)
- GitHub repository (for CI/CD)

### Local Development

1. Start services:
```bash
docker-compose up -d
```

2. Wait for services to be ready (especially Airflow initialization):
```bash
docker-compose logs -f
```

3. Install training dependencies in Airflow container (if needed):
```bash
docker-compose exec airflow-webserver pip install -r /opt/airflow/training/requirements.txt
docker-compose exec airflow-scheduler pip install -r /opt/airflow/training/requirements.txt
```

4. Access services:
- **Airflow UI**: http://localhost:8080 (admin/admin)
- **MLflow UI**: http://localhost:5000
- **Inference API**: http://localhost:8000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000 (admin/admin)

5. Place CSV data files in the `data/` directory for ingestion

6. Trigger the Airflow DAG manually or wait for scheduled execution

### Production Deployment

1. Configure Kubernetes secrets and configmaps
2. Deploy using kubectl:
```bash
kubectl apply -f kubernetes/
```

3. Set up GitHub Actions secrets:
- `DOCKER_REGISTRY`
- `KUBERNETES_CONFIG`

## Usage

### Training a Model

The Airflow DAG automatically triggers on:
- Scheduled intervals
- Manual triggers
- Data file uploads

### Making Predictions

```bash
# Example prediction for iris classification
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'

# Response includes:
# - prediction: class name
# - prediction_proba: probability distribution
# - model_version: current model version
# - latency_seconds: request latency
```

### Rollback

```bash
python scripts/rollback.py --model-name "iris-classifier" --version <previous_version>
```

## Monitoring

Metrics are exported to Prometheus and visualized in Grafana:
- Request latency (p50, p95, p99)
- Throughput (requests/second)
- Error rates
- Data drift detection

## License

MIT

