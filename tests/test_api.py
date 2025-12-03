from fastapi.testclient import TestClient
from api.app import app

client = TestClient(app)

def test_predict_api():
    r = client.post("/predict", json={"sentence": "John lives in Delhi"})
    assert r.status_code == 200

    data = r.json()
    assert "tokens" in data
    assert "tags" in data
    assert len(data["tokens"]) == len(data["tags"])
