"""
Basic tests for inference service.
"""
import pytest
import json
from inference.app import app


@pytest.fixture
def client():
    """Create test client."""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_health_endpoint(client):
    """Test health check endpoint."""
    response = client.get('/health')
    assert response.status_code in [200, 503]  # 503 if model not loaded


def test_predict_endpoint(client):
    """Test prediction endpoint."""
    # Mock data for iris classification
    data = {
        "features": [5.1, 3.5, 1.4, 0.2]
    }
    
    response = client.post(
        '/predict',
        data=json.dumps(data),
        content_type='application/json'
    )
    
    # Should return 200 if model loaded, 503 if not
    assert response.status_code in [200, 503]
    
    if response.status_code == 200:
        result = json.loads(response.data)
        assert 'prediction' in result
        assert 'prediction_proba' in result


def test_metrics_endpoint(client):
    """Test metrics endpoint."""
    response = client.get('/metrics')
    assert response.status_code == 200
    assert response.content_type == 'text/plain; version=0.0.4; charset=utf-8'

