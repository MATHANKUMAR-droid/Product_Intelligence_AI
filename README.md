# Product Intelligence AI
Full-stack product rating prediction and review analytics based on the supplied project document.

## Features
- Pre-launch rating prediction from price, RAM, storage, CPU score, display and battery specifications.
- Post-launch review sentiment analysis using VADER when installed, with an offline lexicon fallback.
- Aspect-level feedback for display, performance, RAM, battery, heating, build quality and storage.
- Hybrid prediction combining specifications and review-derived sentiment features.
- Model metrics: accuracy (defined as prediction within ±0.5 stars), MAE, RMSE and R².
- Feature importance, prediction history, CSV model training and REST API.

## Quick start (Windows)

1. Install Python 3.10+ and Node.js LTS.
2. Extract this ZIP file.
3. Double-click `START_HERE.bat`. It creates the backend virtual environment, installs dependencies, starts both servers, and opens the dashboard.
4. Keep both terminal windows open while using the app.

Frontend: http://localhost:5173  
Backend API docs: http://127.0.0.1:8000/docs

## Run manually (Windows PowerShell)

### Backend
```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Use a supported Python version for which pip can install the packages in `requirements.txt` (Python 3.10+ recommended). API docs: http://127.0.0.1:8000/docs

### Frontend (second terminal)
```powershell
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

## Train with your own CSV
Use the Model Metrics page to upload a CSV. Required column: `rating` (1–5). Optional columns: `price`, `ram_gb`, `storage_gb`, `cpu_score`, `display_inches`, `battery_mah`, and `reviews` (or `review`). At least 20 valid rated rows are required.

## API
- `POST /api/predict/prelaunch`
- `POST /api/analyze/postlaunch`
- `POST /api/predict/hybrid`
- `GET /api/dashboard`
- `GET /api/history`
- `GET /api/insights`
- `POST /api/model/train`

## Research integrity
The supplied project material reports 91.4% accuracy, MAE 0.18, RMSE 0.24 and R² 0.89. These are source-reported values, not independently reproduced here. The app starts with a generated demonstration dataset and persists the trained model locally in the backend folder; its initial metrics are not real-world research results. Train and evaluate on a representative labelled dataset before reporting performance. Confidence is an ensemble-dispersion proxy, not a calibrated probability. Aspect sentiment is a transparent lexicon baseline, not a trained sarcasm detector. The included `data/demo_training_data.csv` is synthetic demonstration data and must not be represented as collected customer data. VADER is optional: install it with `python -m pip install vaderSentiment` to use VADER instead of the built-in offline fallback.

## Included demonstration data

`data/demo_training_data.csv` contains synthetic rows for testing the CSV training workflow. It is not a real product-review dataset. Upload it from the Model Metrics page to test model retraining.
