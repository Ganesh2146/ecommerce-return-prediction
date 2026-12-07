import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="E-Commerce Return Prediction API", version="1.0.0")

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
_model = None


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise HTTPException(status_code=503, detail="Model file not found")
        _model = joblib.load(MODEL_PATH)
    return _model


class OrderRequest(BaseModel):
    product_category: str
    original_price_inr: float
    discount_amount_inr: float
    paid_price_inr: float
    promised_delivery_days: float
    actual_delivery_days: float
    historical_customer_rating: float
    previous_orders: float
    previous_returns: float
    payment_method: str


@app.get("/health")
def health_check():
    return {"status": "healthy", "version": app.version}


@app.post("/predict")
def predict_return(order: OrderRequest):
    model = get_model()
    discount_pct = (
        (order.discount_amount_inr / order.original_price_inr) * 100.0
        if order.original_price_inr > 0
        else 0.0
    )
    discount_pct = max(0.0, min(100.0, discount_pct))
    delivery_delay = order.actual_delivery_days - order.promised_delivery_days
    return_freq = (
        order.previous_returns / order.previous_orders
        if order.previous_orders > 0
        else 0.0
    )
    return_freq = max(0.0, min(1.0, return_freq))

    row = pd.DataFrame(
        [
            {
                "original_price_inr": order.original_price_inr,
                "discount_amount_inr": order.discount_amount_inr,
                "paid_price_inr": order.paid_price_inr,
                "promised_delivery_days": order.promised_delivery_days,
                "actual_delivery_days": order.actual_delivery_days,
                "historical_customer_rating": order.historical_customer_rating,
                "previous_orders": order.previous_orders,
                "previous_returns": order.previous_returns,
                "discount_percentage": discount_pct,
                "delivery_delay": delivery_delay,
                "customer_return_frequency": return_freq,
                "product_category": order.product_category,
                "payment_method": order.payment_method,
            }
        ]
    )

    pred = int(model.predict(row)[0])
    prob = float(model.predict_proba(row)[0][1])
    return {
        "prediction": "Returned" if pred == 1 else "Not Returned",
        "return_probability": round(prob, 4),
    }