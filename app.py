from pathlib import Path
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ev_charging_dataset.csv"
MODEL_PATH = ROOT / "models" / "charging_load_model.pkl"

st.set_page_config(page_title="VoltWise | EV Charging Optimizer", page_icon="⚡", layout="wide")

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #f5f8fc 0%, #edf5f3 100%);}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {padding: 1.5rem 1.8rem; border-radius: 22px; color: white;
background: linear-gradient(110deg, #102a43 0%, #176b61 65%, #2d9b78 100%);
margin-bottom: 1rem;}
.hero h1 {font-size: 2.25rem; margin: 0 0 .35rem 0;}
.hero p {font-size: 1rem; opacity: .92; margin: 0;}
.kpi {background: white; border: 1px solid #e4ecef; border-radius: 16px;
padding: 1rem 1.1rem; box-shadow: 0 5px 18px rgba(16,42,67,.05);}
.kpi-label {color:#60717d; font-size:.85rem;}
.kpi-value {color:#102a43; font-size:1.7rem; font-weight:750;}
.kpi-note {color:#718096; font-size:.78rem;}
section[data-testid="stSidebar"] {background:#102a43;}
section[data-testid="stSidebar"] * {color:#f4f8fb;}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH, parse_dates=["Date_Time"])

@st.cache_resource
def load_model():
    return None

df = load_data()
bundle = load_model()

with st.sidebar:
    st.markdown("## ⚡ VoltWise")
    st.caption("EV charging station intelligence")
    st.markdown("---")
    st.markdown("**Project modules**")
    st.write("📊 Utilization overview")
    st.write("🕒 Peak-hour insights")
    st.write("🤖 Load prediction")
    st.write("🗺️ Station map")
    st.write("🌱 Sustainability")
    st.markdown("---")
    st.caption("Demo dataset • Mysuru-inspired sample locations")
    st.caption("Educational mini-project prototype")

st.markdown("""
<div class="hero">
  <h1>⚡ EV Charging Station Utilization Optimizer</h1>
  <p>Turn charging activity into smarter station planning — monitor demand, anticipate load and explore utilization patterns.</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🕒 Peak-hour analysis", "🤖 Load prediction",
    "🗺️ Station map", "🌱 Carbon savings"
])

with tab1:
    st.subheader("Live-style utilization overview")
    avg_util = df["Utilization_pct"].mean()
    avg_load = df["Charging_Load_kW"].mean()
    total_records = len(df)
    busy_share = (df["Utilization_pct"] >= 75).mean() * 100
    c1, c2, c3, c4 = st.columns(4)
    for col, label, value, note in [
        (c1, "Average utilization", f"{avg_util:.1f}%", "Across sample records"),
        (c2, "Average charging load", f"{avg_load:.1f} kW", "Predicted/observed load field"),
        (c3, "High-utilization records", f"{busy_share:.1f}%", "Records at 75% or above"),
        (c4, "Dataset records", f"{total_records:,}", "Included in this demo")
    ]:
        with col:
            st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)
    st.write("")
    left, right = st.columns([1.4, 1])
    with left:
        hourly = df.assign(Hour=df["Date_Time"].dt.hour).groupby("Hour", as_index=False)["Utilization_pct"].mean()
        fig = px.area(hourly, x="Hour", y="Utilization_pct", markers=True,
                      title="Average station utilization by hour",
                      labels={"Utilization_pct":"Utilization (%)"})
        fig.update_layout(height=350, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig2 = px.histogram(df, x="Charging_Load_kW", nbins=24,
                            title="Charging-load distribution",
                            labels={"Charging_Load_kW":"Charging load (kW)"})
        fig2.update_layout(height=350, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig2, use_container_width=True)
    st.subheader("Recent sample records")
    st.dataframe(df[["Date_Time","Charging_Load_kW","Utilization_pct","Queue_Time_mins","Fleet_Size"]].tail(10),
                 use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Find the busiest charging windows")
    hourly = df.assign(Hour=df["Date_Time"].dt.hour).groupby("Hour", as_index=False).agg(
        Utilization=("Utilization_pct","mean"), Load=("Charging_Load_kW","mean"),
        Queue=("Queue_Time_mins","mean"))
    peak_hour = int(hourly.loc[hourly["Utilization"].idxmax(), "Hour"])
    a, b, c = st.columns(3)
    a.metric("Busiest hour in sample", f"{peak_hour:02d}:00")
    b.metric("Peak average utilization", f"{hourly['Utilization'].max():.1f}%")
    c.metric("Average queue time", f"{hourly['Queue'].mean():.1f} min")
    fig = px.bar(hourly, x="Hour", y="Utilization", color="Utilization",
                 color_continuous_scale="Tealgrn", title="Hourly utilization profile")
    fig.update_layout(height=390, xaxis=dict(dtick=1), margin=dict(l=10,r=10,t=55,b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.info("Optimization idea: encourage flexible charging outside the busiest windows and consider adding capacity where sustained utilization is high.")

with tab3:
    st.subheader("Estimate charging load for a station")
    if bundle is None:
        st.error("Model file is missing. Run `python train_model.py` from the project folder, then refresh this page.")
    else:
        with st.form("prediction_form"):
            x1, x2, x3 = st.columns(3)
            soc = x1.slider("Vehicle state of charge (%)", 0, 100, 35)
            distance = x2.number_input("Distance to destination (km)", 0.0, 300.0, 25.0, 1.0)
            queue = x3.number_input("Current queue time (minutes)", 0.0, 120.0, 12.0, 1.0)
            x4, x5, x6 = st.columns(3)
            temp = x4.slider("Temperature (°C)", 0, 50, 28)
            fleet = x5.number_input("Fleet size nearby", 1, 300, 35)
            capacity = x6.selectbox("Station capacity (charging points)", [4,6,8,10,12])
            hour = st.slider("Expected arrival hour", 0, 23, 18)
            day = st.selectbox("Day", list(range(7)), format_func=lambda d: ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][d])
            submitted = st.form_submit_button("Predict charging load", type="primary")
        if submitted:
            features = bundle["features"]
            row = pd.DataFrame([{
                "State_of_Charge_pct":soc, "Distance_to_Destination_km":distance,
                "Queue_Time_mins":queue, "Temperature_C":temp, "Fleet_Size":fleet,
                "Station_Capacity":capacity, "Hour":hour, "Day":day
            }])[features]
            prediction = float(bundle["model"].predict(row)[0])
            utilization = min(100, prediction/(capacity*11)*100)
            p1,p2 = st.columns(2)
            p1.metric("Estimated charging load", f"{prediction:.1f} kW")
            p2.metric("Estimated station utilization", f"{utilization:.1f}%")
            if utilization >= 80:
                st.warning("High demand expected. Consider directing vehicles to a nearby station or shifting flexible charging.")
            elif utilization >= 55:
                st.info("Moderate-to-high demand expected. Monitor queue conditions.")
            else:
                st.success("Capacity appears available in this scenario.")
        with st.expander("Model evaluation (held-out test data)"):
            m = bundle["metrics"]
            st.write(f"**MAE:** {m['mae']:.2f} kW  |  **RMSE:** {m['rmse']:.2f} kW  |  **R²:** {m['r2']:.3f}")

with tab4:
    st.subheader("Explore sample station activity")
    st.caption("The map uses generated sample coordinates around Mysuru; it does not represent verified live charger locations.")
    map_df = df.sample(min(250, len(df)), random_state=7)[["Latitude","Longitude","Utilization_pct","Charging_Load_kW"]]
    st.map(map_df.rename(columns={"Latitude":"latitude","Longitude":"longitude"}), size=18)
    st.caption("Each point represents a synthetic sample observation, not necessarily a unique physical station.")

with tab5:
    st.subheader("Illustrative sustainability impact")
    st.caption("These are estimates based on user-adjustable assumptions, not measured emissions data.")
    k1,k2 = st.columns(2)
    energy = k1.number_input("Energy delivered through EV charging (kWh)", 0.0, 10000000.0, 25000.0, 500.0)
    grid_factor = k2.number_input("Grid emissions factor (kg CO₂/kWh)", 0.0, 2.0, 0.70, 0.01, format="%.2f")
    ev_factor = st.number_input("Reference petrol vehicle emissions (kg CO₂/km)", 0.0, 1.0, 0.18, 0.01, format="%.2f")
    assumed_km_per_kwh = st.number_input("Assumed EV distance (km/kWh)", 1.0, 15.0, 6.0, 0.5)
    ev_emissions = energy * grid_factor
    equivalent_km = energy * assumed_km_per_kwh
    avoided = max(0, equivalent_km * ev_factor - ev_emissions)
    s1,s2,s3 = st.columns(3)
    s1.metric("Estimated EV distance", f"{equivalent_km:,.0f} km")
    s2.metric("Grid emissions", f"{ev_emissions:,.0f} kg CO₂")
    s3.metric("Illustrative avoided emissions", f"{avoided:,.0f} kg CO₂")
    st.info("The comparison assumes the same travel distance would otherwise be completed by a petrol vehicle. Actual savings depend on vehicle efficiency and the electricity mix.")

st.markdown("---")
st.caption("VoltWise • Academic demonstration prototype • Replace synthetic sample data with verified station data before real-world use.")
