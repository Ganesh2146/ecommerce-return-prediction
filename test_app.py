from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "version" in data


def test_predict():
    payload = {
        "product_category": "Electronics",
        "original_price_inr": 2500.0,
        "discount_amount_inr": 500.0,
        "paid_price_inr": 2000.0,
        "promised_delivery_days": 3.0,
        "actual_delivery_days": 5.0,
        "historical_customer_rating": 4.2,
        "previous_orders": 5.0,
        "previous_returns": 1.0,
        "payment_method": "Card",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] in ["Returned", "Not Returned"]
    assert 0.0 <= data["return_probability"] <= 1.0