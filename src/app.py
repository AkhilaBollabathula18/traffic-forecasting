from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow.pyfunc
import pandas as pd
import uvicorn
import os
from datetime import datetime  # <--- NEW IMPORT

# 1. CONFIGURATION
# ---------------------------------------------------------
# UPDATE THIS WITH YOUR EC2 IP
TRACKING_URI = "http://18.225.11.61:5001"
# ---------------------------------------------------------

# 2. INITIALIZE APP
app = FastAPI(title="Traffic Forecasting API", version="1.0")
models = {}

# 3. DEFINE INPUT SCHEMA
class TrafficInput(BaseModel):
    holiday: int
    temp: float
    rain_1h: float
    snow_1h: float
    clouds_all: int
    weather_main: int
    weather_description: int
    hour: int
    month: int
    day_of_week: int

# 4. LOAD MODELS ON STARTUP
@app.on_event("startup")
def load_models():
    mlflow.set_tracking_uri(TRACKING_URI)
    print("Connecting to MLflow...")
    
    global models
    try:
        print("Loading Random Forest...")
        models["rf"] = mlflow.pyfunc.load_model(model_uri="models:/Traffic_RF/1")
        
        print("Loading GBM...")
        models["gbm"] = mlflow.pyfunc.load_model(model_uri="models:/Traffic_GBM/1")
        
        print("Loading Extra Trees...")
        models["et"] = mlflow.pyfunc.load_model(model_uri="models:/Traffic_ET/1")
        
        print("✅ ALL MODELS LOADED SUCCESSFULLY")
    except Exception as e:
        print(f"❌ FATAL ERROR LOADING MODELS: {e}")

# 5. PREDICTION ENDPOINTS
@app.post("/predict/rf")
def predict_rf(input_data: TrafficInput):
    if "rf" not in models:
        raise HTTPException(status_code=500, detail="Model RF not loaded")
    
    data = pd.DataFrame([input_data.model_dump()])
    prediction = models["rf"].predict(data)
    
    # ADDED TIMESTAMP HERE
    return {
        "model": "Random Forest", 
        "version": 1, 
        "prediction": float(prediction[0]),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/gbm")
def predict_gbm(input_data: TrafficInput):
    if "gbm" not in models:
        raise HTTPException(status_code=500, detail="Model GBM not loaded")
    
    data = pd.DataFrame([input_data.model_dump()])
    prediction = models["gbm"].predict(data)
    
    return {
        "model": "GBM", 
        "version": 1, 
        "prediction": float(prediction[0]),
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/et")
def predict_et(input_data: TrafficInput):
    if "et" not in models:
        raise HTTPException(status_code=500, detail="Model ET not loaded")
    
    data = pd.DataFrame([input_data.model_dump()])
    prediction = models["et"].predict(data)
    
    return {
        "model": "Extra Trees", 
        "version": 1, 
        "prediction": float(prediction[0]),
        "timestamp": datetime.now().isoformat()
    }

@app.get("/")
def home():
    return {"status": "healthy", "models_loaded": list(models.keys())}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)