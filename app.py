import streamlit as st
import joblib
import numpy as np
import pandas as pd 
import folium
from streamlit_folium import st_folium

# Set page config for a professional look
st.set_page_config(
    page_title="AquaStat India| Regional Water Quality Assessment and Machine Learning Inference",
    page_icon="💧",
    layout="wide"
)

# 1. Cached Data and Model Loading
@st.cache_resource
def load_assets():
    try:
        model = joblib.load("water_quality_model.pkl")
        df = pd.read_csv("merged_dataset.csv")
        # Ensure clean geographic data for mapping
        df = df.dropna(subset=['latitude', 'longitude'])
        return model, df
    except Exception as e:
        st.error(f"Error loading project assets: {e}")
        return None, None

model, df = load_assets()

if df is not None and model is not None:
    # 2. Sidebar Navigation & High-level KPIs
    st.sidebar.title("📌 Navigation")
    page = st.sidebar.radio(
        "Go to:",
        ["Dashboard & Metrics", "Predictive Analytics", "Geospatial Map"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📊 Quick Summary")
    st.sidebar.metric("Monitoring Stations", df["station"].nunique())
    st.sidebar.metric("States Covered", df["state"].nunique())
    st.sidebar.metric("Total Records Registered", f"{len(df):,}")

    # ==========================================
    # PAGE 1: DASHBOARD & STATISTICS
    # ==========================================
    if page == "Dashboard & Metrics":
        st.title("📈 Water Quality Dataset Analytics")
        st.write("Comprehensive overview of environmental data points ingested by the system.")
        
        col1, col2, col3 = st.columns(3) 
        with col1: 
            st.metric("Total Features", len(df.columns)) 
        with col2: 
            st.metric("Missing Data Points", int(df.isnull().sum().sum())) 
        with col3:
            good_ratio = (df["water_quality"].mean() * 100) if "water_quality" in df.columns else 0
            st.metric("Overall Good Quality", f"{good_ratio:.1f}%")

        st.markdown("---")
        
        tab1, tab2 = st.tabs(["📄 Data Preview", "📊 Statistical Summary"])
        with tab1:
            st.subheader("Recent Ingestions") 
            st.dataframe(df.head(10), use_container_width=True) 
        with tab2:
            st.subheader("Numerical Feature Distribution") 
            st.dataframe(df.describe(), use_container_width=True)

    # ==========================================
    # PAGE 2: PREDICTION
    # ==========================================
    elif page == "Predictive Analytics":
        st.title("💧 Real-time Water Quality Inference")
        st.write("Input physical and chemical parameters to assess potability.")

        # Grouping inputs into a clean form layout
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 🌍 Geographic References")
                latitude = st.number_input("Latitude", value=float(df['latitude'].mean()), format="%.6f")
                longitude = st.number_input("Longitude", value=float(df['longitude'].mean()), format="%.6f")
                
                st.markdown("#### 🧪 Chemical Metrics")
                ph = st.slider("Potential of Hydrogen (pH)", min_value=0.0, max_value=14.0, value=7.0, step=0.1)
                amonia = st.number_input("Ammonia N (mg/l)", min_value=0.0, value=0.0, format="%.3f")
            
            with col2:
                st.markdown("#### 🌊 Physical Metrics")
                electric_conductivity = st.number_input("Electrical Conductivity (μs/cm)", min_value=0.0, value=200.0)
                turbidity = st.number_input("Turbidity (NTU)", min_value=0.0, value=1.0)
                bod = st.number_input("Biochemical Oxygen Demand (BOD) (mg/l)", min_value=0.0, value=2.0)
                organic_pollution = st.number_input("Organic Pollution Index", min_value=0.0, value=0.0)

            submit_btn = st.form_submit_button("Run Diagnostic Analysis")

        if submit_btn:
            features = np.array([[latitude, longitude, electric_conductivity,
                                  turbidity, amonia, ph, bod, organic_pollution]])

            with st.spinner("Evaluating sample parameters..."):
                prediction = model.predict(features)
                confidence = model.predict_proba(features)

            st.markdown("---")
            res_col1, res_col2 = st.columns([2, 1])
            
            with res_col1:
                if prediction[0] == 1:
                    st.success("### 🧪 Analysis Result: Water Quality is GOOD ✅")
                    st.balloons()
                else:
                    st.error("### 🧪 Analysis Result: Water Quality is POOR ❌")
            
            with res_col2:
                conf_score = confidence[0][1] if prediction[0] == 1 else confidence[0][0]
                st.metric(label="Model Certainty", value=f"{conf_score*100:.2f}%")

    # ==========================================
    # PAGE 3: MAP VISUALIZATION
    # ==========================================
    elif page == "Geospatial Map":
        st.title("🗺️ Geospatial Water Quality Mapping")
        
        # State filter logic up top
        states = sorted(df["state"].dropna().unique())
        selected_state = st.selectbox("Filter Analysis by State", states)
        state_df = df[df["state"] == selected_state]

        m_col1, m_col2 = st.columns([3, 1])
        
        with m_col2:
            st.markdown("#### State Metrics")
            st.metric("Samples Logged", len(state_df))
            if "water_quality" in state_df.columns:
                state_good_percent = state_df["water_quality"].mean() * 100
                st.metric("Safe Water Ratio", f"{state_good_percent:.2f}%")

        with m_col1:
            # Map center dynamically scales to selected data
            map_center = [state_df["latitude"].mean(), state_df["longitude"].mean()]
            m = folium.Map(location=map_center, zoom_start=6, tiles="OpenStreetMap")
            
            # Subsample data if it's massive to maintain map performance
            map_sample = state_df.head(500) 
            
            for _, row in map_sample.iterrows():
                color = "green" if row.get("water_quality") == 1 else "red"
                folium.CircleMarker(
                    location=[row["latitude"], row["longitude"]],
                    radius=5,
                    color=color,
                    fill=True,
                    fill_opacity=0.7,
                    popup=f"Station: {row.get('station', 'Unknown')}"
                ).add_to(m)
                
            st_folium(m, width="100%", height=500, returned_objects=[])
else:
    st.error("Application failed to start. Ensure data dependencies exist in the execution directory.")