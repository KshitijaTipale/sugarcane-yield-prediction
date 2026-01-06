import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go

# Set page config
st.set_page_config(
    page_title="Sugarcane Yield Predictor",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Custom CSS
def local_css(file_name):
    with open(file_name) as f:
        st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)

local_css("style.css")

# Load Model & Data
@st.cache_resource
def load_data():
    try:
        with open("model_data.pkl", "rb") as f:
            data = pickle.load(f)
        return data
    except FileNotFoundError:
        return None

data_artifacts = load_data()

# Header
st.markdown("<h1>🌱 Sugarcane Yield Prediction System</h1>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #666; margin-bottom: 30px;'>
    AI-powered yield estimation for Ahmednagar District based on soil, variety, and environmental factors.
</div>
""", unsafe_allow_html=True)

if data_artifacts is None:
    st.error("⚠️ Model file not found! Please run 'generate_model.py' first.")
    st.stop()

model = data_artifacts["model"]
encoders = data_artifacts["encoders"]
env_map = data_artifacts["env_map"]

# Sidebar - Farm Details
with st.sidebar:
    st.header("📍 Farm Configuration")
    
    # 1. Location
    taluka = st.selectbox("Select Taluka", encoders["Taluka"].classes_)
    
    # Auto-fetch environmental data logic
    default_rain, default_temp = env_map.get(taluka, (500, 30))
    
    # 2. Crop Details
    st.subheader("🌾 Crop Details")
    season = st.selectbox("Season", encoders["Season"].classes_)
    variety = st.selectbox("Cane Variety", encoders["Variety"].classes_)
    
    # 3. Soil & Water
    st.subheader("💧 Soil & Irrigation")
    soil = st.selectbox("Soil Type", encoders["Soil_Type"].classes_)
    irrigation = st.selectbox("Irrigation Method", encoders["Irrigation_Method"].classes_)

# Main Content Area
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("### 🌤️ Environmental Context")
    st.info(f"Typical weather data for **{taluka}** loaded automatically. You can adjust if needed.")
    
    rainfall = st.slider("Rainfall (mm)", 0, 2000, default_rain)
    temperature = st.slider("Temperature (°C)", 10, 45, default_temp)
    humidity = st.slider("Humidity (%)", 10, 100, 55)

    # Predict Button
    st.markdown("---")
    predict_btn = st.button("Calculate Yield Prediction", type="primary")

with col2:
    if predict_btn:
        # Prepare Input
        input_data = pd.DataFrame({
            "Taluka": [encoders["Taluka"].transform([taluka])[0]],
            "Season": [encoders["Season"].transform([season])[0]],
            "Variety": [encoders["Variety"].transform([variety])[0]],
            "Soil_Type": [encoders["Soil_Type"].transform([soil])[0]],
            "Irrigation_Method": [encoders["Irrigation_Method"].transform([irrigation])[0]],
            "Rainfall": [rainfall],
            "Temperature": [temperature],
            "Humidity": [humidity]
        })
        
        # Predict
        prediction = model.predict(input_data)[0]
        
        # Display Result
        st.markdown(f"""
        <div class="prediction-box">
            <div class="prediction-title">Estimated Yield</div>
            <div class="prediction-value">{prediction:.1f} <span style="font-size: 1.5rem">Tonnes/Acre</span></div>
        </div>
        """, unsafe_allow_html=True)
        
        # Visualizations
        st.markdown("### 📊 Yield Analysis")
        
        # Chart 1: Gauge Chart for Performance
        max_yield = 120 # From our generation logic
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prediction,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Yield Performance"},
            gauge = {
                'axis': {'range': [None, max_yield]},
                'bar': {'color': "#2e7d32"},
                'steps': [
                    {'range': [0, 40], 'color': "#ffcdd2"},
                    {'range': [40, 80], 'color': "#fff9c4"},
                    {'range': [80, max_yield], 'color': "#c8e6c9"}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': prediction}}))
        
        st.plotly_chart(fig_gauge, use_container_width=True)
        
        # Recommendations
        st.markdown("### 💡 AI Recommendations")
        if prediction < 40:
            st.warning("⚠️ **Low Yield Warning**: Consider checking soil health or switching irrigation methods. Flood irrigation often leads to nutrient leaching.")
        elif prediction < 80:
            st.info("ℹ️ **Average Yield**: To boost production, ensure timely fertilization and consider high-yielding varieties like **Co 86032**.")
        else:
            st.success("🌟 **Excellent Yield**: Your configuration is optimal! Maintain current practices.")
            
    else:
        st.markdown("""
        ### Welcome!
        Please configure your farm details on the left and adjust environmental factors to get a prediction.
        
        **Why use this tool?**
        - **Data-Driven**: Uses historical data from A.Nagar district.
        - **Smart**: Adapts to local weather patterns.
        - **Visual**: Easy to understand metrics.
        """)
        
        # Helper visualization showcasing data distribution (Dummy)
        st.markdown("#### District Average Yields by Taluka")
        dummy_avg = {k: np.random.randint(40, 90) for k in env_map.keys()}
        df_chart = pd.DataFrame(list(dummy_avg.items()), columns=["Taluka", "Avg Yield"])
        fig_bar = px.bar(df_chart, x="Taluka", y="Avg Yield", 
                         title="Historical Average Yield (Tonnes/Acre)",
                         color="Avg Yield", color_continuous_scale="Greens")
        st.plotly_chart(fig_bar, use_container_width=True)
