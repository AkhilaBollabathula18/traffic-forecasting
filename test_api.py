import requests
import json

# The URL of your local API
url = "http://127.0.0.1:8000"

# Sample Input Data (Added snow_1h)
payload = {
    "holiday": 0,
    "temp": 289.5,
    "rain_1h": 0.0,
    "snow_1h": 0.0,        # <--- ADDED THIS
    "clouds_all": 75,
    "weather_main": 1,
    "weather_description": 2,
    "hour": 9,
    "month": 7,
    "day_of_week": 1
}

print("--- TESTING API ENDPOINTS ---")

# 1. Test Random Forest
try:
    response = requests.post(f"{url}/predict/rf", json=payload)
    if response.status_code == 200:
        print(f"\n📡 Request to Random Forest: {response.status_code}")
        print(f"🔮 Prediction: {response.json()}")
    else:
        print(f"\n❌ Random Forest Failed: {response.text}")
except Exception as e:
    print(f"❌ Connection Failed: {e}")

# 2. Test GBM
try:
    response = requests.post(f"{url}/predict/gbm", json=payload)
    if response.status_code == 200:
        print(f"\n📡 Request to GBM: {response.status_code}")
        print(f"🔮 Prediction: {response.json()}")
    else:
        print(f"\n❌ GBM Failed: {response.text}")
except Exception as e:
    print(f"❌ Connection Failed: {e}")

# 3. Test Extra Trees
try:
    response = requests.post(f"{url}/predict/et", json=payload)
    if response.status_code == 200:
        print(f"\n📡 Request to Extra Trees: {response.status_code}")
        print(f"🔮 Prediction: {response.json()}")
    else:
        print(f"\n❌ Extra Trees Failed: {response.text}")
except Exception as e:
    print(f"❌ Connection Failed: {e}")