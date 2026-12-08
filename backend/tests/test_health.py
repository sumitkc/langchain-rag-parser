from datetime import datetime


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "healthy"
    timestamp = datetime.fromisoformat(body["timestamp"])
    assert timestamp.tzinfo is not None
