# Deployment Guide

## Prerequisites

1. **Kubernetes Cluster**: Access to a Kubernetes cluster (minikube, GKE, EKS, AKS, etc.)
2. **Docker Registry**: Access to a container registry (Docker Hub, GCR, ECR, etc.)
3. **kubectl**: Kubernetes CLI tool configured
4. **GitHub Repository**: For CI/CD pipeline

## Step 1: Set Up MLflow Model Registry

1. Ensure MLflow is accessible from your Kubernetes cluster
2. For production, consider using a managed MLflow service or deploy MLflow server separately

## Step 2: Configure GitHub Actions Secrets

In your GitHub repository, add the following secrets:

- `DOCKER_REGISTRY`: Your Docker registry URL (e.g., `docker.io/username` or `gcr.io/project-id`)
- `DOCKER_USERNAME`: Docker registry username
- `DOCKER_PASSWORD`: Docker registry password or token
- `KUBERNETES_CONFIG`: Base64-encoded kubeconfig file content

To encode kubeconfig:
```bash
cat ~/.kube/config | base64 -w 0
```

## Step 3: Build and Push Docker Image

### Manual Build (for testing)

```bash
cd inference
docker build -t inference-service:latest .
docker tag inference-service:latest <REGISTRY>/inference-service:latest
docker push <REGISTRY>/inference-service:latest
```

## Step 4: Deploy to Kubernetes

1. Update the MLflow tracking URI in `kubernetes/configmap.yaml`:
```yaml
data:
  tracking-uri: "http://your-mlflow-service:5000"
```

2. Apply Kubernetes manifests:
```bash
kubectl apply -f kubernetes/configmap.yaml
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

3. Verify deployment:
```bash
kubectl get pods -l app=inference-service
kubectl get services inference-service
```

## Step 5: Set Up Prometheus

1. Update `monitoring/prometheus.yml` to match your Kubernetes service discovery configuration

2. Deploy Prometheus:
```bash
kubectl create configmap prometheus-config --from-file=monitoring/prometheus.yml
# Create Prometheus deployment (use Helm chart or manual deployment)
```

## Step 6: Set Up Grafana

1. Deploy Grafana with dashboard provisioning:
```bash
kubectl create configmap grafana-datasources --from-file=monitoring/grafana/datasources/
kubectl create configmap grafana-dashboards --from-file=monitoring/grafana/dashboards/
# Deploy Grafana (use Helm chart or manual deployment)
```

2. Access Grafana UI and import the dashboard

## Step 7: Configure Model Promotion

1. Train a model using the Airflow pipeline
2. Register the model in MLflow Model Registry
3. Transition model to "Production" stage:
```python
from mlflow.tracking import MlflowClient

client = MlflowClient()
client.transition_model_version_stage(
    name="iris-classifier",
    version=1,
    stage="Production"
)
```

## Step 8: Test the Deployment

1. Port-forward to access the service:
```bash
kubectl port-forward service/inference-service 8000:8000
```

2. Test the API:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [5.1, 3.5, 1.4, 0.2]}'
```

3. Check metrics:
```bash
curl http://localhost:8000/metrics
```

## Rollback Procedure

If performance issues are detected:

1. Identify the previous model version
2. Run rollback script:
```bash
python scripts/rollback.py \
  --model-name "iris-classifier" \
  --version <previous_version> \
  --mlflow-uri "http://your-mlflow-service:5000"
```

3. Reload model in inference service:
```bash
curl -X POST http://localhost:8000/reload-model
```

## Monitoring Alerts

Set up alerts in Prometheus/Grafana for:
- High error rates (> 5%)
- High latency (p95 > 1s)
- Data drift detected
- Model health check failures

## Troubleshooting

### Model not loading
- Check MLflow connectivity from Kubernetes pods
- Verify model is in "Production" stage
- Check pod logs: `kubectl logs <pod-name>`

### Metrics not appearing
- Verify Prometheus can scrape the service
- Check service endpoints configuration
- Verify `/metrics` endpoint is accessible

### CI/CD pipeline failing
- Check GitHub Actions secrets are set correctly
- Verify Docker registry access
- Check Kubernetes cluster access

