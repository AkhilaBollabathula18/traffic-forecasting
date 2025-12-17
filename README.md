End-to-End MLOps: Metro Interstate Traffic Volume Forecasting

📌 Project Overview & Problem Statement  
This project implements a complete, production-grade MLOps pipeline to forecast traffic volume on westbound Interstate 94 (Minneapolis-St. Paul). It moves beyond simple model training to build a robust, reproducible, and scalable machine learning system.  

The Business Problem:  
Traffic congestion causes significant economic loss through delayed logistics, increased fuel consumption, and wasted commuter time. By accurately predicting hourly traffic volume based on weather conditions (temperature, rain, snow) and time signals (hour, day of week), city planners can implement proactive traffic management (like ramp metering), and logistics companies can optimize delivery routes to avoid peak congestion.  

The Solution:  
We built a distributed machine learning system that simulates a real-world enterprise environment:  
1.	Ingests & Validates: Raw data is pulled from the UCI Machine Learning Repository and rigorously cleaned to remove sensor errors.
2.	Remote Tracking: Experiments are not lost in local notebooks. We use a centralized AWS EC2 server backed by PostgreSQL and S3 to track every parameter and metric.
3.	Automated Evaluation: We utilize H2O AutoML to scout the best algorithms and then manually fine-tune the top contenders (Random Forest, GBM, Extra Trees) to select a definitive "Champion".
4.	Production Deployment: The best model is served via a high-performance FastAPI REST interface, allowing for real-time predictions with strictly validated inputs.
5.	Continuous Monitoring: The system proactively monitors for "Data Drift" (model decay) over time using Evidently AI, ensuring we know when the model needs retraining.

🏗 System Architecture  
The project moves beyond local notebooks to a professional cloud-based architecture designed for scalability and collaboration:  
•	Compute:  
o	Local Machine: Handles data processing, training execution, and inference testing.  
o	AWS EC2 (Tracking Server): Acts as the centralized "Control Tower," hosting the MLflow server to log experiments from any location.  
•	Storage:  
o	Metadata: Neon PostgreSQL (Cloud Database) stores lightweight run metrics, parameters, and tags.  
o	Artifacts: AWS S3 Bucket acts as the "Vault," storing heavy model binaries (pickle files) and visualizations.  
•	Orchestration: uv replaces standard pip/virtualenv workflows, offering lightning-fast dependency resolution and strict environment isolation.  
•	Frameworks: Scikit-Learn (Modeling), MLflow (Lifecycle Management), FastAPI (Serving), Evidently AI (Observability).  

⚙️ Prerequisites & Installation  
1. System Requirements  
•	Python: 3.10 or higher.  
•	Package Manager: uv (A modern, extremely fast Python package manager written in Rust).  
•	AWS Account: Active account with access to EC2 (for the server) and S3 (for storage).  
•	Postgres Database: A connection string for a Postgres DB (we recommend the Neon.tech Free Tier or AWS RDS).  
2. Environment Setup & Dependencies  
Clone the repository and install all required libraries. We use uv to lock dependencies, ensuring that the code runs exactly the same way on your machine as it does in production.

# 1. Clone the repo
git clone <your-repo-url>
cd traffic-forecasting

# 2. Initialize uv (only if starting fresh, otherwise skip to step 3)
uv init

# 3. Install Data Science Libraries
Includes standard tools for manipulation and modeling
uv add pandas numpy requests scikit-learn h2o

# 4. Install MLOps & Cloud Infrastructure Libraries
boto3' is strictly required for the local client to verify credentials 
and upload artifacts to the S3 bucket.
uv add mlflow boto3

# 5. Install API & Deployment Libraries
FastAPI for the server and uvicorn for the ASGI worker
uv add fastapi uvicorn pydantic

# 6. Install Monitoring Libraries
We pin Evidently to a stable version to prevent API breaking changes
uv add "evidently==0.4.33" sniffio

Alternatively, if you already have the pyproject.toml file included in the repo, you can simply run this single command to sync everything:
uv sync

3. AWS Credentials
To allow your local machine's training scripts to upload trained model artifacts to the S3 bucket, you must authorize your environment.
(Replace the values below with your actual IAM User Access Keys):  
Mac/Linux:  
export AWS_ACCESS_KEY_ID="YOUR_ACCESS_KEY"  
export AWS_SECRET_ACCESS_KEY="YOUR_SECRET_KEY"  
export AWS_DEFAULT_REGION="us-east-1"  
  
Windows (PowerShell):  
$Env:AWS_ACCESS_KEY_ID="YOUR_ACCESS_KEY"  
$Env:AWS_SECRET_ACCESS_KEY="YOUR_SECRET_KEY"  
$Env:AWS_DEFAULT_REGION="us-east-1"  

  
🚀 How to Run the Pipeline (Step-by-Step)  
Phase 1: Data Engineering  
We download the raw data and apply strict cleaning rules to prepare it for regression. This includes:  
•	Filtering Outliers: Removing physically impossible data points (e.g., 0 Kelvin temperature or impossible rainfall amounts).  
•	Chronological Sorting: Traffic data is time-series data. We strictly sort by date to prevent "data leakage" (training on future data to predict the past).  
•	Splitting: 35% Train, 35% Validate, 30% Test.  
uv run src/data_prep.py  
  
Output: Generates three clean files in data/processed/: train.csv, validate.csv, test.csv.  
Phase 2: AutoML Discovery  
We use H2O AutoML to automatically test dozens of algorithms on the training set. This acts as a "Scout," identifying which algorithm families work best for this specific problem topology.  
uv run src/automl_search.py  
  
Result: The leaderboard identified Random Forest, Gradient Boosting (GBM), and Extra Trees as the top 3 candidates.  

Phase 3: Manual Training & Remote Logging  
We execute three standalone training scripts. Unlike notebooks, these scripts are production-ready files. They connect to our Remote MLflow Server on AWS (http://18.191.2.107:5001) to log performance metrics (RMSE, R2) and upload the trained model artifacts to the S3 bucket.  
# Train Model 1: Random Forest  
uv run src/train_rf.py  
  
# Train Model 2: Gradient Boosting  
uv run src/train_gbm.py  
  
# Train Model 3: Extra Trees  
uv run src/train_et.py  

  
Phase 4: Model Registry & Championship  
1.	Open the MLflow UI in your browser: http://18.191.2.107:5001  
2.	Navigate to the Experiment to compare the runs side-by-side.  
3.	Champion Selection: We identified that Random Forest achieved the lowest RMSE (~553) and best generalization.  
4.	Registry: We registered the Traffic_RF model and assigned it the @champion alias. This modern aliasing system replaces the legacy "Staging/Production" tags and tells the API exactly which version to load.

Phase 5: Deployment (REST API)  
We serve the Champion model using FastAPI. Upon startup, the API connects to the MLflow Registry, resolves the @champion alias, and downloads the correct model binary from S3 automatically.  
uv run src/app.py   
  
The server will start locally on http://0.0.0.0:8000  
Testing the API:  
Keep the server running, open a new terminal, and run the client test script. This mimics a user or frontend application sending a prediction request:  
uv run test_api.py  
  
Expected Output: A JSON response containing the prediction, model version, and a timestamp log.  

Phase 6: Model Drift Analysis (Monitoring)  
Models degrade as the world changes. We simulate the passage of time by comparing our Training data (Reference, 2012-2016) against the Test data (Current, 2017-2018) using Evidently AI.  
uv run src/drift_analysis.py  
  
Output: Generates drift_report.html. Open this file in your web browser to visualize the dashboard. Red bars indicate features where the statistical distribution has significantly shifted.

📊 Results Summary  
Champion Model Performance  
The evaluation on the validation set yielded the following results:  
Model	RMSE (Lower is Better)	R² Score (Higher is Better)	Status  
Random Forest	553.6	0.921	🏆 Champion  
Extra Trees	570.6	0.917	Challenger  
Gradient Boosting	613.0	0.904	Challenger  
Drift Analysis Findings  
The Evidently report detected significant Data Drift in features like temp and weather_main between the training period and the testing period. This statistically proves that traffic patterns and weather correlations shift over time, confirming the necessity of this MLOps pipeline to trigger periodic retraining.  

📂 Project Structure  
traffic-forecasting/  
├── data/                  # Raw and processed datasets (Ignored by Git for size)  
├── src/  
│   ├── app.py             # FastAPI Server application  
│   ├── data_prep.py       # Data cleaning and chronological splitting logic  
│   ├── automl_search.py   # H2O AutoML discovery script  
│   ├── train_rf.py        # Random Forest training script (Logs to Remote MLflow)  
│   ├── train_gbm.py       # Gradient Boosting training script (Logs to Remote MLflow)  
│   ├── train_et.py        # Extra Trees training script (Logs to Remote MLflow)  
│   └── drift_analysis.py  # Evidently AI monitoring script  
├── screenshots/           # Evidence of MLflow, Swagger, and Drift Reports  
├── pyproject.toml         # Dependency definitions (uv)  
└── README.md              # Project documentation  


