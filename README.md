# ⚡ EV Charging Station Utilization Optimizer (VoltWise)

A ready-to-run academic mini-project built with **Python, Streamlit, Pandas, Plotly and Scikit-learn**.

## Included modules
1. Utilization overview with KPI cards and charts
2. Peak-hour analysis
3. Machine-learning charging-load prediction (Random Forest)
4. Interactive map of **synthetic sample coordinates around Mysuru**
5. Illustrative carbon-savings calculator

## Project structure
```text
EV_Charging_Station_Utilization_Optimizer/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── ev_charging_dataset.csv
├── models/
│   └── charging_load_model.pkl
└── assets/
    └── voltwise_logo.svg
```

## Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted folder in VS Code.
4. Open Terminal → New Terminal.
5. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
6. Install libraries:
   ```bash
   pip install -r requirements.txt
   ```
7. Start the dashboard:
   ```bash
   python -m streamlit run app.py
   ```
8. The browser should open at `http://localhost:8501`.

## If the model file is missing
The ZIP includes a trained model. If you delete it or want to retrain:
```bash
python train_model.py
```
Then restart Streamlit.

## Dataset
`data/ev_charging_dataset.csv` contains 1,500 generated sample observations. It is synthetic data designed for demonstration and learning. It is **not live data** and should not be presented as measurements from real charging stations.

Target variable: `Charging_Load_kW`

Input features:
- State of charge (%)
- Distance to destination (km)
- Queue time (minutes)
- Temperature (°C)
- Fleet size
- Station capacity
- Hour and day derived from timestamp

## Model
A Random Forest Regressor predicts charging load in kW. The app shows MAE, RMSE and R² from a held-out test set. Metrics depend on the included synthetic dataset and are not evidence of real-world predictive performance.

## Troubleshooting
- **`streamlit` is not recognized:** run `python -m streamlit run app.py`.
- **Module not found:** activate your virtual environment and run `pip install -r requirements.txt`.
- **Port 8501 is busy:** run `python -m streamlit run app.py --server.port 8502`.
- **Model missing:** run `python train_model.py`.
- Run commands from the project root (the folder containing `app.py`).

## Academic note
This is a working prototype for a mini-project. Before deployment or operational use, replace synthetic data with a validated dataset, verify the assumptions, and test model performance on real station data.
