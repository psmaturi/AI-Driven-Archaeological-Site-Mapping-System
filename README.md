<p align="center">
  <img src="docs/screenshots/home.png" alt="AI-Driven Archaeological Site Mapping System" width="100%" />
</p>

<h1 align="center">AI-Driven Archaeological Site Mapping System</h1>

<p align="center">
  <strong>An AI platform that detects, segments and assesses erosion risk at archaeological sites from a single aerial or satellite image.</strong><br/>
  <em>See what the land is hiding.</em>
</p>

<p align="center">
  <img alt="React 18" src="https://img.shields.io/badge/React-18-1c1c1e?logo=react&logoColor=61DAFB" />
  <img alt="TypeScript" src="https://img.shields.io/badge/TypeScript-5-1c1c1e?logo=typescript&logoColor=3178C6" />
  <img alt="Vite" src="https://img.shields.io/badge/Vite-5-1c1c1e?logo=vite&logoColor=646CFF" />
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-Python%203.11-1c1c1e?logo=fastapi&logoColor=009688" />
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DeepLabV3%2B-1c1c1e?logo=pytorch&logoColor=EE4C2C" />
  <img alt="YOLOv8" src="https://img.shields.io/badge/YOLOv8-detection-1c1c1e" />
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-erosion%20model-1c1c1e" />
  <img alt="mAP50" src="https://img.shields.io/badge/YOLO%20mAP50-0.83-3f8f5b" />
</p>

---

## Why this project

Archaeological sites are fragile and hard to survey. Walking them is slow, and the features that matter, such as ruined walls, structures and fallen blocks, are easy to miss under vegetation. Erosion then quietly destroys what is left.

- **Surveyors** need a fast first look at what is on the ground, without covering every metre on foot.
- **Conservation teams** need to know which sites are most exposed to slope, rainfall and loss of plant cover.
- **Researchers** need results they can inspect and trust, not a single unexplained number.

This system takes one image and its coordinates and combines object detection, pixel-level land-cover segmentation and live terrain data. It then returns an explainable erosion-risk estimate through a web interface.

> **Project Status:** Functional prototype / internship project  
> **Data Status:** The detection and segmentation models are trained on real annotated imagery. The erosion model is trained on **synthetic data** (see [Known limitations](#known-limitations)).

## Screenshots

| Home page | Analysis result |
|---|---|
| ![Home page](docs/screenshots/home.png) | ![Analysis result](docs/screenshots/analysis.png) |

## Features

### Detection
- **YOLOv8s object detection** for five classes: `boulders`, `others`, `ruins`, `structures`, `vegetation`.
- Adjustable **confidence threshold** and per-class visibility toggles.
- Colour-coded boxes with a confidence score for every detection.

### Segmentation
- **DeepLabV3+ (ResNet34)** labels every pixel of the image.
- Reports the **share of the scene** covered by vegetation, ruins, structures and boulders.
- Overlay and heatmap views to inspect what the model sees.

### Erosion risk
- **Erosion probability** with a LOW / MODERATE / HIGH label from an XGBoost classifier.
- Combines image findings with **slope, elevation, 30-day rainfall and soil type** for the given latitude and longitude.
- Terrain data is fetched live from public APIs (Open-Elevation, Open-Meteo, SoilGrids).

### Explainability
- **SHAP values** show which factors push the risk up or down.
- Optional **Groq LLM summary** that explains the result in plain language, with a built-in local explanation as fallback.

### Interface
- A home page that explains the project, and a separate analysis tool.
- Tabbed image views: Combined, Original, Detection, Segmentation and Heatmap.
- Land-composition bars, terrain metric cards and a risk-driver chart.
- Backend health indicator, coordinate validation and clear error messages.

## Engineering highlights

- **Multi-model pipeline:** detection, segmentation and a tabular risk model run behind one `/api/predict` call.
- **Separated layers:** FastAPI routing, the inference bridge, terrain feature extraction, the erosion model and the AI explainers are independent modules.
- **Models loaded once:** YOLO, DeepLab and XGBoost are loaded at start-up and reused for every request.
- **Graceful degradation:** if a public terrain API is slow or down, the pipeline retries once and then falls back to neutral defaults. It never mixes real and invented values within one slope calculation.
- **Feature-schema awareness:** the bridge inspects the loaded erosion model and builds the matching feature vector for it.
- **Reproducible training:** scripts for the detector, the segmentation network, the synthetic dataset and the erosion model are included, along with saved evaluation reports in `artifacts/`.
- **No-dependency routing:** the React app uses a small hash router, so the frontend has just two runtime dependencies (`react` and `react-dom`).

## Architecture

```
┌───────────────────────────── Frontend ─────────────────────────────┐
│ React 18 · TypeScript · Vite                                       │
│ Home page  ·  Analysis tool (upload, controls, results)            │
└────────────────────────────────┬───────────────────────────────────┘
                                 │ POST /api/predict  (multipart)
┌────────────────────────────────▼───────────────────────────────────┐
│ FastAPI backend                                                    │
│  └─ Inference bridge (predict_bridge.py)                           │
│       ├─ YOLOv8s ............ detections + confidence              │
│       ├─ DeepLabV3+ ......... per-pixel classes, class ratios      │
│       ├─ Terrain extractor .. elevation · slope · rainfall · soil  │
│       ├─ XGBoost ............ erosion probability                  │
│       ├─ SHAP ............... top risk drivers                     │
│       └─ Explainer .......... Groq LLM, or local fallback          │
└────────────────┬───────────────────────────────┬───────────────────┘
        ┌────────▼─────────┐            ┌────────▼────────────────────┐
        │ Model weights    │            │ Public terrain APIs         │
        │ best.pt · .pth   │            │ Open-Elevation · Open-Meteo │
        │ erosion_model.pkl│            │ SoilGrids                   │
        └──────────────────┘            └─────────────────────────────┘
```

| Layer | Technology |
|---|---|
| Frontend | React 18, TypeScript, Vite, plain CSS and canvas animation |
| Backend | Python 3.11, FastAPI, Uvicorn |
| Detection | Ultralytics YOLOv8s |
| Segmentation | PyTorch, segmentation-models-pytorch (DeepLabV3+, ResNet34) |
| Erosion model | XGBoost, scikit-learn, pandas, NumPy |
| Explainability | SHAP, Groq API (optional) |
| Terrain data | Open-Elevation, Open-Meteo, SoilGrids |
| Data tooling | pycocotools, OpenCV |

## Example workflow

1. A surveyor uploads an aerial photo of a temple site and enters its coordinates, for example `15.335, 76.460` for Hampi.
2. YOLOv8 marks the ruins, structures, boulders and vegetation it finds.
3. DeepLabV3+ labels every pixel and reports the share of each class.
4. The backend fetches elevation, slope, 30-day rainfall and soil type for that location.
5. XGBoost combines these with the segmentation ratios and returns an erosion probability.
6. SHAP shows which factors drove the score, and the result page presents overlays, metrics, risk level and an explanation.

## Data and evaluation

### Datasets

| Dataset | Train | Valid | Test | Format |
|---|---:|---:|---:|---|
| Object detection (`dataset/`) | 648 | 61 | 31 | YOLO labels, 5 classes |
| Segmentation (`seg_dataset/`) | 648 | 61 | 31 | COCO masks, 6 classes (background + 5) |
| Erosion (`terrain_model/erosion_dataset.csv`) | 800 | 200 | n/a | 1,000 **synthetic** rows, 8 features |

### Results

Saved reports and plots are in [`artifacts/model_metrics_20260329/`](artifacts/model_metrics_20260329).

| Model | Evaluated on | Result |
|---|---|---|
| YOLOv8s detector (80 epochs) | validation split | precision 0.90 · recall 0.72 · **mAP50 0.83** · mAP50-95 0.59 |
| DeepLabV3+ (ResNet34) | validation split, 61 images | pixel accuracy 0.80 · **macro IoU 0.62** · macro Dice 0.77 |
| XGBoost erosion classifier | 200 held-out **synthetic** rows | accuracy 0.905 · ROC-AUC 0.966 |

> The XGBoost scores measure how well the model learned a hand-written labelling rule on generated data. They say nothing about accuracy on real erosion.

## Getting started

**Prerequisites:** Python 3.10+ (3.11 tested), Node.js 18+.

```bash
git clone https://github.com/psmaturi/AI-Driven-Archaeological-Site-Mapping-System.git
cd AI-Driven-Archaeological-Site-Mapping-System

# 1. Backend: http://localhost:8000
python -m venv venv
venv\Scripts\activate                 # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cd backend
python -m uvicorn main:app --port 8000

# 2. Frontend: http://localhost:5173 (new terminal)
cd geo-ai-react
npm install
npm run dev
```

The Vite dev server proxies `/api` to `http://localhost:8000`. Open the app, click **Launch analysis**, upload an image from `dataset/test/images/` and enter coordinates.

The trained weights are included (`models/deeplab_model.pth`, `runs/detect/yolov8s_archaeology2/weights/best.pt`, `terrain_model/erosion_model.pkl`), so no training is needed to run the app. An optional Streamlit version is available with `streamlit run app.py`.

## API

Interactive documentation is at `http://localhost:8000/docs` once the backend is running.

| Route | Description |
|---|---|
| `GET /api/health` | Service health check |
| `POST /api/predict` | Run the full pipeline on an uploaded image |

`POST /api/predict` accepts multipart form fields:

| Field | Type | Notes |
|---|---|---|
| `image` | file | Aerial or satellite image |
| `lat`, `lon` | number | Site coordinates |
| `confidence` | number | Detection threshold, default `0.25` |
| `show_vegetation`, `show_ruins`, `show_structures`, `show_boulders`, `show_others` | bool | Class visibility |
| `use_ai_insight` | bool | Use the Groq summary |
| `api_key` | string | Optional Groq key |

The response contains `probability`, `riskLabel`, `explanation`, `metrics`, `shap` and base64 `images` (original, detection, segmentation, combined, heatmap).

## Training

```bash
python scripts/training/train_seg.py              # YOLOv8 detector
python scripts/training/train_deeplab_seg.py      # DeepLabV3+ segmentation
python terrain_model/generate_dataset_v3.py       # synthetic erosion dataset
python terrain_model/train_xgboost.py             # erosion classifier
```

Run the scripts from the repository root. COCO masks are generated with `scripts/data_prep/convert_coco_to_masks.py`.

## Project structure

```
AI-Driven-Archaeological-Site-Mapping-System/
├── backend/             FastAPI service (/api/predict, /api/health)
├── geo-ai-ui/server/    Inference bridge used by the backend
├── geo-ai-react/        React + TypeScript + Vite frontend
│   └── src/             Home, Analyzer, HeroCanvas, types, styles
├── terrain_model/       Erosion model, dataset generator, feature extractor, AI explainers
├── scripts/
│   ├── training/        Detector and segmentation training
│   ├── data_prep/       COCO to mask conversion
│   ├── inference/       Demo and prediction scripts
│   └── reporting/       Evaluation artifact generation
├── models/              DeepLab weights, base YOLO weights
├── runs/                Trained YOLOv8s detector (best.pt)
├── dataset/             YOLO detection dataset
├── seg_dataset/         COCO segmentation dataset
├── config/              data.yaml
├── artifacts/           Saved metrics, curves, confusion matrices
├── docs/screenshots/
└── app.py               Optional Streamlit interface
```

## Configuration

| Variable | Purpose |
|---|---|
| `GROQ_API_KEY` | Optional. Enables the LLM-written insight. Can also be entered in the UI. |

Without a key, the app uses its built-in local explanation.

## Known limitations

- **The erosion model is trained on synthetic data.** Labels come from a hand-written formula (`terrain_model/generate_dataset_v3.py`), not measured erosion. Treat the probability as an indicative risk score, not a validated prediction.
- Terrain data comes from free public APIs that are sometimes slow or unavailable. When a lookup fails, neutral defaults are used (for example 350 m elevation and 10° slope).
- Rainfall is the total of the previous 30 days, so results depend on the season.
- The detection and segmentation models are trained on a small dataset of Indian heritage sites (Hampi, Khajuraho, Nalanda, Pattadakal). Performance on very different terrain or imagery is untested.
- There is no automated test suite yet. The pipeline was verified manually, end to end, on the test images.

## Roadmap

- Replace the synthetic erosion labels with real, field-measured erosion data
- Automated backend and frontend tests
- Map-based coordinate picker and EXIF GPS reading
- Export of analysis results as a PDF report
- Batch analysis of many images and comparison of a site over time
- Larger, more varied training data and class-balance analysis
- Docker setup for one-command deployment

## What I learned

This project gave me hands-on experience with:

- Training and evaluating an object detector (YOLOv8) and a segmentation network (DeepLabV3+)
- Preparing COCO annotations and converting them into training masks
- Combining image-based models with tabular features in a single XGBoost model
- Pulling live data from public APIs and handling their failures safely
- Making model outputs explainable with SHAP
- Building a FastAPI backend that serves several models from one endpoint
- Building a React and TypeScript frontend with canvas animation and a custom router
- Spotting data and unit mismatches between training and inference, and being honest about what a synthetic-data model can claim

## Author

**Maturi Pardha Saradhi**<br/>
AIML Intern, Infosys Springboard

## Acknowledgement

Developed as part of the AIML internship at **Infosys Springboard**.

---

<p align="center">© AI-Driven Archaeological Site Mapping · Detection, segmentation and erosion risk for heritage sites</p>
