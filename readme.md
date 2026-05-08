## Fake News Detector API

A FastAPI service that classifies news text as fake or real using a TF-IDF + LinearSVC model.

### Features

- REST API with `/predict`, `/health`, and `/metrics` endpoints
- Text cleaning and TF-IDF vectorization
- Model artifacts persisted under `artifacts/`

### Project Structure

- [app.py](app.py)
- [requirements.txt](requirements.txt)
- [utils/data_preprocessor.py](utils/data_preprocessor.py)
- [utils/model_trainer.py](utils/model_trainer.py)
- [utils/helper.py](utils/helper.py)
- `data/` (CSV datasets)
- `artifacts/` (model and vectorizer)

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Train the Model

This trains and saves the model and vectorizer to `artifacts/`.

```bash
python utils/model_trainer.py
```

### Run the API

```bash
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` for a basic endpoint list.

### API Endpoints

- `GET /` -> service info
- `POST /predict` -> classify text
- `GET /health` -> health check
- `GET /metrics` -> placeholder

#### Predict Example

```bash
curl -X POST "http://127.0.0.1:8000/predict?text=The%20economy%20is%20growing%20fast"
```

Response shape:

```json
{
	"prediction class": 0,
	"prediction label": "real news"
}
```

### Data

The training data is loaded from `data/` (expected: `True.csv`, `Fake.csv`, and `combined.csv`).
If you want to rebuild `combined.csv`, use the `merge_data` helper in
[utils/data_preprocessor.py](utils/data_preprocessor.py).

### Notes

- Ensure the `artifacts/` directory contains `model.pkl` and `vectorizer.pkl` before starting the API.
- If you see a scikit-learn version mismatch warning when loading the model, retrain with your current environment.
