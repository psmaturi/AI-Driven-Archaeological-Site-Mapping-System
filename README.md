# AI-Driven Archaeological Site Mapping System

An end-to-end AI system that analyses aerial / satellite imagery of archaeological sites. It **detects** features on the
ground, **segments** land cover, and **predicts erosion risk** by combining the image findings with live terrain and
weather data. Results are explained with SHAP and an optional LLM-written summary.

> Infosys Springboard Internship project, by **Maturi Pardha Saradhi**, AIML Intern.

## Features

| Capability | Model / Method | Output |
|---|---|---|
| Object detection | YOLOv8s | Boxes + confidence for `boulders`, `others`, `ruins`, `structures`, `vegetation` |
| Land-cover segmentation | DeepLabV3+ (ResNet34) | Per-pixel classes and the share of each class in the scene |
| Erosion risk | XGBoost classifier | Probability and a LOW / MODERATE / HIGH label |
| Explainability | SHAP + optional Groq LLM | Top risk drivers and a plain-language insight |
| Terrain context | Open-Elevation, Open-Meteo, SoilGrids | Elevation, slope, 30-day rainfall, soil type for the given coordinates |

## How it works

1. Upload an image and enter its latitude and longitude.
2. The backend runs YOLOv8 detection and DeepLabV3+ segmentation.
3. Slope, elevation, rainfall and soil are fetched for the location.
4. The XGBoost model combines terrain features with the segmentation ratios and returns the erosion probability.
5. The UI shows overlays, land composition, terrain metrics, the risk level and the SHAP drivers.

## Project structure

```
backend/          FastAPI service (/api/predict, /api/health)
geo-ai-ui/server/ Inference pipeline used by the backend (predict_bridge.py)
geo-ai-react/     React + TypeScript + Vite frontend (home page + analysis tool)
terrain_model/    Erosion model, dataset generator, feature extractor, AI explainers
scripts/          Training, data preparation, inference and reporting scripts
models/           DeepLab weights, erosion model checkpoints, base YOLO weights
runs/             Trained YOLOv8s detector (best.pt)
dataset/          YOLO detection dataset (train / valid / test)
seg_dataset/      COCO segmentation dataset
config/           data.yaml
artifacts/        Saved evaluation metrics, curves and confusion matrices
app.py            Optional Streamlit app
```

## Getting started

**Requirements:** Python 3.10+, Node.js 18+.

```bash
# 1. Backend
pip install -r requirements.txt
cd backend
python -m uvicorn main:app --port 8000

# 2. Frontend (new terminal)
cd geo-ai-react
npm install
npm run dev          # http://localhost:5173
```

The Vite dev server proxies `/api` to `http://localhost:8000`.

### Optional: AI insight

Enable "Generate AI insight" in the UI and paste a [Groq](https://console.groq.com) API key, or set `GROQ_API_KEY` in
the backend environment. Without a key the app falls back to a built-in local explanation.

### API

`POST /api/predict` (multipart form): `image`, `lat`, `lon`, optional `confidence`, `show_<class>` flags,
`use_ai_insight`, `api_key`. Returns the probability, risk label, explanation, metrics, SHAP values and base64 images.

## Training

```bash
python scripts/training/train_seg.py            # YOLOv8 detector
python scripts/training/train_deeplab_seg.py    # DeepLabV3+ segmentation
python terrain_model/generate_dataset_v3.py     # synthetic erosion dataset
python terrain_model/train_xgboost.py           # erosion classifier
```

Run the terrain scripts from the repository root. Evaluation reports are stored in `artifacts/`.

## Known limitations

- **The erosion model is trained on synthetic data.** The labels come from a hand-written formula
  (`terrain_model/generate_dataset_v3.py`), not real erosion measurements. Treat the probability as an indicative risk
  score, not a measured value. Real labelled data would improve it.
- Terrain data comes from free public APIs, which are sometimes slow or unavailable. When a lookup fails, the app uses
  neutral defaults (for example 350 m elevation and 10° slope).
- Rainfall is the total of the previous 30 days, so results depend on the season.

## Author

**Maturi Pardha Saradhi**, AIML Intern, Infosys Springboard
