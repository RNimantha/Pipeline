# Contributing

## Development Setup

1. Clone the repository
2. Set up Python virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

3. Start services with Docker Compose:
```bash
docker-compose up -d
```

## Code Style

- Follow PEP 8 for Python code
- Use type hints where appropriate
- Add docstrings to functions and classes
- Run `black` and `flake8` before committing

## Testing

Run tests:
```bash
pytest tests/
```

## Adding New Features

1. Create a feature branch
2. Add tests for new functionality
3. Ensure all tests pass
4. Update documentation
5. Submit a pull request

## Project Structure Guidelines

- **airflow/dags/**: Airflow DAG definitions
- **training/**: Training scripts and data validation
- **inference/**: Inference service code
- **kubernetes/**: K8s deployment manifests
- **monitoring/**: Prometheus and Grafana configs
- **scripts/**: Utility scripts (rollback, etc.)
- **tests/**: Test files

