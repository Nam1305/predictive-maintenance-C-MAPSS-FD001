# Predictive Maintenance: Remaining Useful Life & Machine-Stop Policy

Predicting the Remaining Useful Life (RUL) of turbofan engines from multivariate sensor data (NASA C-MAPSS FD001), and turning those predictions into a cost-based decision on when to stop a machine for maintenance.

> Work in progress.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Data: NASA C-MAPSS. Download https://data.nasa.gov/docs/legacy/CMAPSSData.zip and extract it to `data/raw/`.

## Notebooks

| # | Notebook | Topic |
|---|---|---|
| 0 | `00_setup_and_data.ipynb` | Environment, first look at the data |
