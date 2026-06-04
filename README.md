# Flight Delay Prediction API

`flight-delay-prediction-api` is a realistic airline machine learning portfolio project. It predicts whether a scheduled flight is likely to be delayed by at least 15 minutes using operational features such as weather severity, airport congestion, inbound aircraft delay, turnaround time, crew changes, and maintenance flags.

## Business Context

Airlines run on tight operational margins. A single late aircraft can create downstream delays, missed connections, gate conflicts, crew legality issues, and passenger disruption. A delay-risk model helps operations teams prioritize intervention before departure, for example by assigning extra ground staff, swapping aircraft, resequencing gates, or proactively communicating risk to customer service teams.

This project simulates that workflow with a clean end-to-end machine learning system:

- Generate a realistic airline operations dataset.
- Explore the delay drivers visually.
- Train and compare baseline and nonlinear models.
- Save the best model as a reusable prediction pipeline.
- Serve predictions through a FastAPI endpoint.
- Validate behavior with pytest tests.

## Project Architecture

```text
flight-delay-prediction-api/
  README.md
  requirements.txt
  Dockerfile
  pyproject.toml
  .dockerignore
  .gitattributes
  .gitignore
  data/
    raw/
    processed/
  models/
  notebooks/
    exploratory_analysis.ipynb
  reports/
    figures/
  src/
    __init__.py
    api.py
    config.py
    evaluate_model.py
    exploratory_analysis.py
    features.py
    generate_data.py
    metrics.py
    prediction_service.py
    schemas.py
    train_model.py
  tests/
    test_api.py
    test_features.py
```

## Dataset

The dataset is generated locally by `src/generate_data.py`. No external APIs or external datasets are required.

Each row represents one scheduled flight and includes:

- `flight_id`
- `origin_airport`
- `destination_airport`
- `aircraft_type`
- `scheduled_departure_hour`
- `day_of_week`
- `month`
- `route_distance_km`
- `previous_leg_delay_minutes`
- `turnaround_time_minutes`
- `weather_severity`
- `airport_congestion_score`
- `crew_change_required`
- `maintenance_flag`
- `delay_minutes`
- `delay_risk`

The target is binary:

- `delay_risk = 1` when `delay_minutes >= 15`
- `delay_risk = 0` otherwise

The synthetic data intentionally reflects airline operations logic:

- Bad weather increases delay probability.
- High airport congestion increases delay probability.
- Short turnaround time increases delay probability.
- Previous leg delay propagates into the next flight.
- Maintenance flags introduce larger operational risk.
- Random noise keeps the dataset realistic rather than deterministic.

## Machine Learning Approach

The training script compares two models:

- Logistic Regression: strong interpretable baseline.
- Random Forest Classifier: nonlinear model that captures interactions between weather, congestion, aircraft type, and turnaround pressure.

Both models use the same preprocessing pipeline:

- Numeric features are scaled.
- Categorical features are one-hot encoded.
- The fitted preprocessing steps are saved with the final model using `joblib`.

Metrics reported:

- Accuracy: overall share of correct predictions.
- Precision: when the model predicts delay risk, how often it is correct.
- Recall: how many true delay-risk flights the model catches.
- F1 score: balance between precision and recall.
- ROC-AUC: ranking quality across probability thresholds.

## Run Locally on Windows

From PowerShell:

```powershell
git clone https://github.com/Wildwolf423/Flight-delay-API.git
cd Flight-delay-API
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Generate the dataset:

```powershell
python -m src.generate_data
```

Create exploratory charts:

```powershell
python -m src.exploratory_analysis
```

Train the model:

```powershell
python -m src.train_model
```

Evaluate the saved model:

```powershell
python -m src.evaluate_model
```

Run tests:

```powershell
python -m pytest
```

Start the API:

```powershell
python -m uvicorn src.api:app --reload
```

Open the interactive docs:

```text
http://127.0.0.1:8000/docs
```

Health check response:

```json
{
  "status": "ok",
  "model_available": true,
  "model_name": "flight_delay_model.joblib"
}
```

## Example API Request

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/predict" `
  -ContentType "application/json" `
  -Body '{"origin_airport":"AMS","destination_airport":"CDG","aircraft_type":"B737","scheduled_departure_hour":18,"day_of_week":5,"month":7,"route_distance_km":430,"previous_leg_delay_minutes":20,"turnaround_time_minutes":35,"weather_severity":0.7,"airport_congestion_score":0.8,"crew_change_required":true,"maintenance_flag":false}'
```

Example response:

```json
{
  "delay_risk_prediction": 1,
  "delay_risk_probability": 0.82,
  "risk_level": "High",
  "explanation": "High risk driven by severe weather, high airport congestion, inbound aircraft delay, and tight turnaround."
}
```

## Docker

The Docker image generates the synthetic dataset and trains the model during build, so the container is ready to serve predictions when it starts.

```powershell
docker build -t flight-delay-prediction-api .
docker run -p 8000:8000 flight-delay-prediction-api
```

## Generated Artifacts

The repository intentionally does not commit generated runtime artifacts:

- `data/raw/*.csv`
- `data/processed/*.csv`
- `models/*.joblib`
- `reports/figures/*.png`
- `reports/*.json`

These files are reproducible with the commands above and are excluded from Git and Docker build context where appropriate.

## Production Improvements

A production version would add:

- Real operational data from airline, airport, weather, aircraft rotation, and maintenance systems.
- Time-aware validation to avoid leakage across future schedules.
- Model monitoring for drift in weather, seasonality, airport congestion, and delay rates.
- Feature store integration for consistent online and offline features.
- Authentication, request logging, and trace IDs for API usage.
- CI/CD pipelines for tests, image builds, and deployment.
- Batch scoring for daily operations planning.
- Human-in-the-loop feedback from operations controllers.

## Interview Talking Points

- Why a 15-minute threshold is operationally meaningful in airline delay reporting.
- How delay propagation from previous aircraft legs affects downstream schedules.
- Why recall matters when the business cost of missing high-risk flights is high.
- Why Logistic Regression is a useful baseline before using Random Forest.
- How preprocessing is packaged with the model to avoid training-serving skew.
- How FastAPI turns the model into a practical service for operations teams.
- How synthetic data can encode domain assumptions when real data is unavailable.
