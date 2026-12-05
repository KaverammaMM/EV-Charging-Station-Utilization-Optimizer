from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ev_charging_dataset.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA, parse_dates=["Date_Time"])
    df["Hour"] = df["Date_Time"].dt.hour
    df["Day"] = df["Date_Time"].dt.dayofweek
    features = [
        "State_of_Charge_pct", "Distance_to_Destination_km",
        "Queue_Time_mins", "Temperature_C", "Fleet_Size",
        "Station_Capacity", "Hour", "Day"
    ]
    X, y = df[features], df["Charging_Load_kW"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(
        n_estimators=160, max_depth=14, min_samples_leaf=2,
        random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions))
    }
    joblib.dump({"model": model, "features": features, "metrics": metrics},
                MODEL_DIR / "charging_load_model.pkl")
    print("Model saved to models/charging_load_model.pkl")
    print(f"MAE: {metrics['mae']:.2f} kW | RMSE: {metrics['rmse']:.2f} kW | R²: {metrics['r2']:.3f}")

if __name__ == "__main__":
    main()
