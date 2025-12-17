import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from evidently import ColumnMapping

def run_drift_analysis():
    print("Loading data for Drift Analysis...")
    # Reference = The data the model learned from (Train)
    reference = pd.read_csv("data/processed/train.csv")
    
    # Current = The new data simulating production (Test)
    current = pd.read_csv("data/processed/test.csv")
    
    # Define which columns are which
    # We explicitly map them to ensure 'snow_1h' is treated correctly
    column_mapping = ColumnMapping()
    column_mapping.target = 'traffic_volume'
    column_mapping.numerical_features = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 'hour', 'month', 'day_of_week']
    column_mapping.categorical_features = ['holiday', 'weather_main', 'weather_description']
    
    print("Calculating Drift Metrics (This may take a minute)...")
    
    # Initialize the Report with the Presets
    # DataDriftPreset: Checks if input features (X) changed
    # TargetDriftPreset: Checks if the target (y) changed
    drift_report = Report(metrics=[
        DataDriftPreset(), 
        TargetDriftPreset()
    ])
    
    drift_report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)
    
    # Save the report
    output_path = "drift_report.html"
    drift_report.save_html(output_path)
    
    print(f"SUCCESS: Drift report saved to {output_path}")
    print("Open this file in your browser to analyze the results.")

if __name__ == "__main__":
    run_drift_analysis()