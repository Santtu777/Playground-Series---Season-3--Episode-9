# Kaggle Playground Series S3E9 — Concrete Strength Prediction

A solution to the [Kaggle Playground Series Season 3, Episode 9](https://www.kaggle.com/competitions/playground-series-s3e9) competition, which involves predicting the compressive strength of concrete based on its mixture composition.

## Problem

Regression task: predict concrete compressive strength (MPa) from 8 input features describing the concrete mix.

**Features:**
- `CementComponent` — cement quantity (kg/m³)
- `BlastFurnaceSlag` — blast furnace slag (kg/m³)
- `FlyAshComponent` — fly ash (kg/m³)
- `WaterComponent` — water (kg/m³)
- `SuperplasticizerComponent` — superplasticizer (kg/m³)
- `CoarseAggregateComponent` — coarse aggregate (kg/m³)
- `FineAggregateComponent` — fine aggregate (kg/m³)
- `AgeInDays` — curing age (days)

## Approach

### Data
- Merges competition training data with the original [UCI Concrete Compressive Strength dataset](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) (~1,030 extra samples)
- Deduplicates merged rows
- Engineers a `Water/Cement` ratio feature

### Models
- **Neural Network** (primary): 2-layer dense network (128→128→1), RMSprop optimizer, MSE loss
- **Ridge Regression** (baseline): tuned via GridSearchCV with repeated k-fold CV

### Training
- 80/20 train/validation split
- Z-score normalization
- ModelCheckpoint saves best weights by validation loss

## Setup

```bash
pip install -r requirements.txt
```

Download the competition data from Kaggle and place the following files in the project root:
- `train.csv`
- `test.csv`

Then open and run `Model.ipynb`.

## Results

Predictions are written to `result.csv` for submission.
