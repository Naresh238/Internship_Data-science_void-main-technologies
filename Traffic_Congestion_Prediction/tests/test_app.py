import pytest
import app as traffic_app


@pytest.fixture
def client():
    traffic_app.app.config["TESTING"] = True

    with traffic_app.app.test_client() as test_client:
        yield test_client


def test_homepage_loads(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.get_json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_prediction_rejects_empty_json(client):
    response = client.post("/predict", json={})

    assert response.status_code == 400


def test_prediction_rejects_missing_features(client):
    response = client.post(
        "/predict",
        json={"temp": 290}
    )

    assert response.status_code == 400
    assert "missing_features" in response.get_json()


def test_prediction_accepts_complete_input(client):
    model = traffic_app.model

    required_features = list(
        model.named_steps["preprocessor"].feature_names_in_
    )

    sample = {}

    for feature in required_features:
        if feature == "holiday":
            sample[feature] = "No Holiday"
        elif feature == "weather_main":
            sample[feature] = "Clear"
        else:
            sample[feature] = 0

    response = client.post("/predict", json=sample)

    assert response.status_code == 200

    data = response.get_json()
    assert data["success"] is True
    assert isinstance(data["predicted_traffic_volume"], (int, float))
