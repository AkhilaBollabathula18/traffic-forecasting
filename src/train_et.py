import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import math

# UPDATE THIS WITH YOUR EC2 IP
TRACKING_URI = "http://18.225.11.61:5001"

def train():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment("Traffic_Forecasting_Prod")
    
    print("Loading data...")
    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/validate.csv")
    
    X_train = train_df.drop(columns=['traffic_volume', 'date_time'])
    y_train = train_df['traffic_volume']
    X_val = val_df.drop(columns=['traffic_volume', 'date_time'])
    y_val = val_df['traffic_volume']
    
    print("Starting Extra Trees Training...")
    
    with mlflow.start_run(run_name="Extra_Trees_Manual"):
        # Extra Trees Parameters
        params = {
            "n_estimators": 100,
            "max_depth": 20,
            "random_state": 42
        }
        mlflow.log_params(params)
        
        # Train
        et = ExtraTreesRegressor(**params)
        et.fit(X_train, y_train)
        
        # Evaluate
        predictions = et.predict(X_val)
        rmse = math.sqrt(mean_squared_error(y_val, predictions))
        mae = mean_absolute_error(y_val, predictions)
        r2 = r2_score(y_val, predictions)
        
        print(f"Validation RMSE: {rmse}")
        print(f"Validation R2:   {r2}")
        
        # Log
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)
        
        print("Uploading Extra Trees model to S3...")
        mlflow.sklearn.log_model(et, "model")
        print("Extra Trees Run Complete.")

if __name__ == "__main__":
    train()