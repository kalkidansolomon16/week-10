## Ethiopia Financial Inclusion Forecast (KAIM Week 10)

Forecasting system for Ethiopia’s financial inclusion progress on:

- **Access**: Account ownership rate (Global Findex definition)
- **Usage**: Digital payment adoption rate (Global Findex definition)

This repo follows the Week 10 challenge spec and uses the provided unified-schema dataset.

### Project structure

- `data/`: source + exported raw data and processed outputs
- `notebooks/`: Task notebooks (EDA, impact modeling, forecasting)
- `src/`: reusable loading/validation/modeling utilities
- `dashboard/`: Streamlit app
- `reports/`: exported figures and reports

### Setup

Create/activate a virtual environment, then:

```bash
pip install -r requirements.txt
```

### Export the provided Excel data to `data/raw/`

```bash
python -m src.fi_forecast.export_raw
```

### Task 1 enrichment (writes `data/processed/` + log)

```bash
python -m src.fi_forecast.run_task1_enrich
```

### Run notebooks

Open the notebooks in `notebooks/` after exporting `data/raw/`.

### Run the dashboard

```bash
streamlit run dashboard/app.py
```

## Ethiopia Financial Inclusion Forecast (KAIM Week 10)

Forecasting system for Ethiopia’s financial inclusion progress on:

- **Access**: Account ownership rate (Global Findex definition)
- **Usage**: Digital payment adoption rate (Global Findex definition)

This repo follows the Week 10 challenge spec and uses the provided unified-schema dataset.

### Project structure

- `data/`: source + exported raw data and processed outputs
- `notebooks/`: Task notebooks (EDA, impact modeling, forecasting)
- `src/`: reusable loading/validation/modeling utilities
- `dashboard/`: Streamlit app
- `reports/`: exported figures

### Setup

Create/activate a virtual environment, then:

```bash
pip install -r requirements.txt
```

### Export the provided Excel data to `data/raw/`

```bash
python -m src.fi_forecast.export_raw
```

### Task 1 enrichment (writes `data/processed/` + log)

```bash
python -m src.fi_forecast.run_task1_enrich
```

### Run notebooks

Open the notebooks in `notebooks/` after exporting `data/raw/`.

### Run the dashboard

```bash
streamlit run dashboard/app.py
```


