# Predictive Maintenance: Remaining Useful Life & Machine-Stop Policy

Predicting the **Remaining Useful Life (RUL)** of turbofan engines from multivariate sensor data (NASA C-MAPSS FD001), then turning those predictions into a **cost-based decision on when to stop each machine for maintenance**.

**Live demo:** [Fleet Health Monitor dashboard](https://phamhoangnam-pm-dashboard.static.hf.space). It replays the real sensor history of 20 held-out engines, predicts RUL every cycle, and raises warnings and maintenance stops.

## Results at a glance

| | |
|---|---|
| Best model | **Gradient Boosting** on rolling-window features: test **RMSE 14.1** (linear baseline 16.7, predict-the-mean 43.1) |
| Deep learning | **LSTM in PyTorch**, 3-seed ensemble: test RMSE 15.0. It did not beat Gradient Boosting on 100 training engines |
| Explainability | **SHAP** and permutation importance agree (Spearman 0.90): temperature `s4`, pressure `s2`, bypass ratio `s15`, `s11` and core speed `s9`/`s14` drive the prediction |
| Decision | Stopping when predicted RUL ≤ 11 cycles costs **34% less than scheduled maintenance** (bootstrap 90% CI: 29–39%) with **0/20 unplanned failures** and 95% of engine life used |

## Problem

A plant can maintain machines in three ways:

1. **Run to failure**: cheap until the machine breaks, then very expensive (scrap, line stop, major repair).
2. **Scheduled maintenance** every T cycles: safe, but engine lifetimes in FD001 range from 128 to 362 cycles, so a fixed T must be short enough for the weakest engine and wastes the life of the others.
3. **Predictive maintenance**: watch each machine's sensors, predict how many cycles it has left, and stop it just before it fails.

This project builds option 3 end to end and measures how much it saves compared with options 1 and 2.

## Data

[NASA C-MAPSS](https://data.nasa.gov/docs/legacy/CMAPSSData.zip), subset **FD001**: simulated turbofan engines, one operating condition, one fault mode.

- **Train:** 100 engines run to failure (20,631 rows). Each row is one cycle: 3 operating settings + 21 sensors.
- **Test:** 100 engines cut off at a random point before failure; the true RUL at the last cycle is given in `RUL_FD001.txt`.
- 7 sensors are constant or near-constant and are dropped; **14 sensors** are kept.

## Approach

| Step | Notebook | What it does |
|---|---|---|
| 0 | [`00_setup_and_data`](notebooks/00_setup_and_data.ipynb) | Load the data, engine lifetime distribution |
| 1 | [`01_eda`](notebooks/01_eda.ipynb) | Drop constant sensors, align sensors to failure, correlation between sensors |
| 2 | [`02_labels_and_split`](notebooks/02_labels_and_split.ipynb) | RUL labels capped at 125, **engine-level** train/validation split (80/20), leakage experiment |
| 3 | [`03_features_and_baseline`](notebooks/03_features_and_baseline.ipynb) | Rolling-window mean / std / slope (windows 10 and 30 → 84 features), Linear Regression, Ridge, RMSE / MAE / NASA score |
| 4 | [`04_tree_models`](notebooks/04_tree_models.ipynb) | Decision Tree, Random Forest, Gradient Boosting, `RandomizedSearchCV` with `GroupKFold` |
| 5 | [`05_lstm_pytorch`](notebooks/05_lstm_pytorch.ipynb) | LSTM on 30-cycle sequences, training loop, early stopping, learning curves |
| 6 | [`06_explainability`](notebooks/06_explainability.ipynb) | Permutation importance, SHAP summary / waterfall / dependence, drop-column test |
| 7 | [`07_maintenance_policy`](notebooks/07_maintenance_policy.ipynb) | Cost simulation: run-to-failure vs scheduled vs predictive, threshold sweep, sensitivity |

Shared code lives in [`src/pm/`](src/pm/): data loading and labels ([`data.py`](src/pm/data.py)), rolling features and metrics ([`features.py`](src/pm/features.py)).

### Avoiding leakage

Rows from the same engine are strongly correlated, so a random row split puts near-identical rows in train and validation. With 30-cycle rolling features, a random row split reports validation RMSE ≈ 9, while the honest engine-level split gives ≈ 23 for the same model. Every split in the project is by engine (`GroupShuffleSplit`, `GroupKFold`), the scaler sits inside a `Pipeline`, and the official test set is used **once**, after all choices were made on validation.

![Random row split vs engine split](reports/figures/02_leakage_experiment.png)

### Models

| Model | Val RMSE | Val MAE | Test RMSE | Test NASA score |
|---|---|---|---|---|
| Baseline: predict the mean | 41.7 | 36.9 | 43.1 | 33,629 |
| Ridge (α = 100), 84 rolling features | 15.0 | 11.8 | 16.7 | 438 |
| Decision Tree (max_depth = 7) | 15.9 | 10.9 | – | – |
| Random Forest (200 trees) | 12.1 | 8.7 | – | – |
| **Gradient Boosting (tuned)** | **11.5** | **8.1** | **14.1** | **288** |
| LSTM, 1 layer, hidden 32 (mean ± std of 3 seeds) | 12.4 ± 0.2 | 8.6 | 15.5 ± 1.1 | 285–711 |
| LSTM ensemble (3 seeds) | 11.9 | 8.4 | 15.0 | 403 |

- Validation: 20 held-out engines, every cycle, RUL capped at 125. Test: last cycle of each of the 100 test engines, true RUL **not** capped; models retrained on all 100 training engines with the chosen hyperparameters.
- NASA score is asymmetric: a **late** prediction (model says more life is left than there is) is penalised more than an early one, because late means the machine fails before maintenance. Test score is the sum over 100 engines.
- Gradient Boosting: `HistGradientBoostingRegressor`, learning rate 0.035, 198 iterations, `min_samples_leaf` 181, chosen by random search with 5-fold `GroupKFold` (CV RMSE 13.7).
- LSTM: 30 cycles × 14 standardised sensors → 1 LSTM layer (hidden 32) → Linear. Adam (lr 1e-3), MSE loss, early stopping with patience 10. Test RMSE varies from 14.1 to 16.7 between seeds, which is why results are reported over 3 seeds.

![Gradient Boosting on the 100 test engines](reports/figures/04_test_pred.png)

**Why Gradient Boosting over the LSTM?** With 100 training engines, the hand-made rolling features already capture the degradation trend, and the tree model is more accurate, stable across seeds, faster to train and easier to explain.

### Explainability

The two methods rank the same group of sensors on top. The drop-column test shows why single-feature importances must be read with care: removing any one sensor raises CV RMSE by at most 0.24 because correlated sensors carry the same information, but removing the core-speed pair `s9` + `s14` together raises it by 1.44.

![SHAP and permutation importance by sensor](reports/figures/06_shap_by_sensor.png)

SHAP dependence plots show a flat-then-break shape at a threshold (for example `s4_mean10` ≈ 1412.5), which explains why linear models underfit. The worst late prediction on test (engine 67, +32 cycles) has sensors that look healthier than 90% of engines at the same true RUL: a data limit, not a model bug, and the reason the stop rule needs a safety margin.

### Machine-stop policy

Cost model (assumptions): planned maintenance `C_pm = 1`, unplanned failure `C_fail = 10`. Policies are compared by **cost per 1,000 operating cycles**, so wasted life is priced in automatically. T and θ are chosen on **out-of-fold** predictions of the 80 training engines and reported on the 20 validation engines (test engines cannot be simulated: their data stop before failure).

| Policy (20 validation engines) | Cost / 1,000 cycles | Unplanned failures | Mean wasted cycles | Saving vs scheduled |
|---|---|---|---|---|
| Run to failure | 49.14 | 20/20 | 0 | – |
| Scheduled maintenance (T = 127) | 7.87 | 0/20 | 76.5 | 0% |
| **Predictive, Gradient Boosting (θ = 11)** | **5.17** | **0/20** | **10.1** | **34% (29–39%)** |
| Predictive, Gradient Boosting (θ = 16, safety margin) | 5.32 | 0/20 | 15.6 | 32% |
| Predictive, Ridge (θ = 18) | 5.28 | 0/20 | 14.1 | 33% |
| Perfect model (reference) | 4.94 | 0/20 | 1.0 | 37% |

![Cost per 1,000 cycles vs threshold θ](reports/figures/07_cost_vs_theta.png)

- **The cost curve is asymmetric.** θ* − 5 costs 84% more (8 failures); θ* + 5 costs only 3% more. In deployment a margin is cheap insurance: θ = 16 still saves 32%.
- **Sensitivity.** For `C_fail / C_pm` = 5, 10, 20 the predictive policy stays 34–41% cheaper than scheduled maintenance.
- **Choose the threshold by cost, not by a classification metric.** Framed as "will it fail within 30 cycles?", the F1-optimal threshold (θ = 31) costs 12% more than the cost-optimal one.
- **Where the value comes from.** Ridge already reaches 88% of the maximum possible saving and Gradient Boosting 92%. Most of the value comes from switching to condition-based maintenance; a better model adds the rest.

## Dashboard

[`app/`](app/) is a FastAPI + vanilla JS dashboard that simulates a fleet of engines in a plant-style (ISA-101) interface: live RUL per engine, warning / critical thresholds with hysteresis, maintenance stops, failures and running cost, and a per-engine comparison of all models. A `/api/predict` endpoint takes a sensor history and returns RUL and alarm level, so the simulation source can be replaced by real data. The dashboard models are retrained on the 80 training engines only, so the 20 replayed engines are never seen in training. A static build ([`deploy/`](deploy/)) is hosted on Hugging Face Spaces (link at the top).

## Limitations and next steps

- **Simulated, clean data.** FD001 has one operating condition, one fault mode and complete run-to-failure histories. Real plant data has missing values, several operating regimes (FD002/FD004 would need per-regime normalisation) and few recorded failures.
- **Small validation set.** The policy is evaluated on 20 engines; the bootstrap interval (29–39%) shows the uncertainty.
- **Assumed costs.** `C_pm` and `C_fail` are assumptions; the sensitivity analysis covers ratios 5–20, but real costs should come from the plant.
- **No uncertainty on the prediction.** Quantile regression or conformal intervals would let the stop rule use "RUL lower bound ≤ θ" instead of a fixed margin.
- **Without run-to-failure data**, the same pipeline would start from anomaly detection (Isolation Forest, autoencoder) on healthy-machine data.
- **Production** would add a streaming data pipeline, drift monitoring and scheduled retraining.

## Reproduce

```bash
python -m venv .venv
.venv\Scripts\activate                  # Windows; on Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

1. Download [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) and extract the `.txt` files to `data/raw/`.
2. Run the notebooks in order (`00` → `07`). Notebook `02` writes the engine split to `data/processed/split_units.json`, which later notebooks read; `04` and `05` save models to `models/`. Seeds are fixed (`random_state = 42`, `torch.manual_seed`), so results match the tables above.
3. Dashboard (optional):

   ```bash
   python -m app.backend.dashboard_models          # train the dashboard models once (~1 min)
   python -m uvicorn app.backend.main:app --port 8000
   ```

   Open http://localhost:8000. Details in [`app/README.md`](app/README.md).

## Repository structure

```
predictive-maintenance/
├── notebooks/        00–07, one notebook per step
├── src/pm/           shared code: data loading, RUL labels, rolling features, metrics
├── app/              FastAPI backend + vanilla JS dashboard
├── deploy/           static build of the dashboard for Hugging Face Spaces
├── reports/
│   ├── figures/      plots saved by the notebooks
│   └── results/      metric tables (CSV) saved by the notebooks
├── data/             C-MAPSS data (not in git)
├── models/           trained models (not in git)
├── GLOSSARY.md       glossary of the ML/DL terms used, by step (Vietnamese)
└── PLAN.md           project plan and step-by-step notes (Vietnamese)
```

Notebook prose and figure labels are in Vietnamese; code, technical terms and this README are in English.
