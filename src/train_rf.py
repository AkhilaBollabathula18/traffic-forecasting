import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math

# ---------------------------------------------------------
# CONFIGURE THIS URL TO MATCH YOUR EC2 SERVER
# Example: "http://18.191.2.107:5001"
TRACKING_URI = "http://18.225.11.61:5001" 
# ---------------------------------------------------------

def train():
    # 1. Setup MLflow
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("Traffic_Forecasting_Prod")
    
    print("Loading data...")
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validate.csv")
    
    # Separate Features (X) and Target (y)
    # We drop 'date_time' because models can't handle raw date strings
    X_train = train_df.drop(columns=['traffic_volume', 'date_time'])
    y_train = train_df['traffic_volume']
    
    X_val = val_df.drop(columns=['traffic_volume', 'date_time'])
    y_val = val_df['traffic_volume']
    
    print("Starting Random Forest Training...")
    
    # 2. Start MLflow Run
    with mlflow.start_run(run_name="Random_Forest_Manual"):
        
        # Hyperparameters
        params = {
            "n_estimators": 100,
            "max_depth": 20,
            "random_state": 42
        }
        
        # Log Parameters to EC2
        mlflow.log_params(params)
        
        # Train Model
        rf = RandomForestRegressor(**params)
        rf.fit(X_train, y_train)
        
        # Predict on Validation
        predictions = rf.predict(X_val)
        
        # Calculate Metrics
        rmse = math.sqrt(mean_squared_error(y_val, predictions))
        mae = mean_absolute_error(y_val, predictions)
        r2 = r2_score(y_val, predictions)
        
        print(f"Validation RMSE: {rmse}")
        print(f"Validation MAE:  {mae}")
        print(f"Validation R2:   {r2}")
        
        # Log Metrics to EC2
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        # Log Model to S3 (via EC2)
        print("Uploading model to S3...")
        mlflow.sklearn.log_model(rf, "model")
        
        print("Run Complete. Check MLflow UI.")

if __name__ == "__main__":
    train()