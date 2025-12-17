import h2o
from h2o.automl import H2OAutoML
import os

# Initialize H2O cluster
h2o.init()

# Paths
TRAIN_PATH = "data/processed/train.csv"

def run_automl():
    print(f"Loading training data from {TRAIN_PATH}...")
    
    # Load data into H2O memory
    train = h2o.import_file(TRAIN_PATH)
    
    # Identify Predictors (X) and Target (y)
    y = "traffic_volume"
    x = train.columns
    x.remove(y)
    x.remove("date_time") # We don't use the raw timestamp string for training
    
    print("Starting H2O AutoML run (Max 10 models)...")
    # Run AutoML
    aml = H2OAutoML(max_models=10, seed=1, project_name="traffic_forecast")
    aml.train(x=x, y=y, training_frame=train)
    
    # View the Leaderboard
    print("\n--- AUTOML LEADERBOARD ---")
    lb = aml.leaderboard
    print(lb.head(rows=10))
    
    # Get the top model types
    print("\n--- RECOMMENDATION ---")
    print("Based on this leaderboard, select the top 3 distinct algorithm families")
    print("(e.g., XGBoost, GBM, DRF, or DeepLearning) for Phase 5.")

if __name__ == "__main__":
    run_automl()