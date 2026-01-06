import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# 1. Define Constants & Data Sources for Ahmednagar Area
TALUKAS = [
    "Akole", "Jamkhed", "Karjat", "Kopargaon", "Nagar", "Nevasa", 
    "Parner", "Pathardi", "Rahata", "Rahuri", "Sangamner", 
    "Shevgaon", "Shrigonda", "Shrirampur"
]

SEASONS = ["Adsali", "Pre-seasonal", "Suru", "Ratoon"]

VARIETIES = [
    "CoM 0265", "Co 86032", "Co 92005", "Co 8014", "Co 671", "MS 10001"
]

SOIL_TYPES = [
    "Black Cotton", "Red Loamy", "Alluvial", "Clay", "Silty Loam"
]

IRRIGATION_METHODS = ["Drip", "Flood", "Sprinkler"]

# Environmental base data (approximate for A.Nagar region)
# Format: Taluka: (Avg Rainfall mm, Avg Temp C)
TALUKA_ENV_MAP = {
    "Akole": (1200, 28),      # High rain, hilly
    "Jamkhed": (600, 32),     # Drier
    "Karjat": (550, 33),
    "Kopargaon": (500, 31),
    "Nagar": (650, 30),
    "Nevasa": (580, 31),
    "Parner": (550, 30),
    "Pathardi": (620, 32),
    "Rahata": (520, 31),
    "Rahuri": (540, 30),
    "Sangamner": (450, 30),   # Rain shadow
    "Shevgaon": (610, 32),
    "Shrigonda": (530, 33),
    "Shrirampur": (510, 31),
}

# 2. Generate Synthetic Data
num_samples = 2000
data = []

np.random.seed(42)

for _ in range(num_samples):
    taluka = np.random.choice(TALUKAS)
    season = np.random.choice(SEASONS)
    variety = np.random.choice(VARIETIES)
    soil = np.random.choice(SOIL_TYPES)
    irrigation = np.random.choice(IRRIGATION_METHODS)
    
    # Base Environmental Data + Noise
    base_rain, base_temp = TALUKA_ENV_MAP[taluka]
    rainfall = int(np.random.normal(base_rain, 50))
    temperature = int(np.random.normal(base_temp, 2))
    humidity = int(np.random.normal(55, 10)) # Avg humidity
    
    # Calculate Base Yield (Assumptions for logic)
    # Start with a base yield of 40 tons/acre
    yield_est = 40.0
    
    # Adjust for Irrigation (Drip is best)
    if irrigation == "Drip": yield_est += 15
    elif irrigation == "Sprinkler": yield_est += 8
    
    # Adjust for Soil
    if soil == "Black Cotton": yield_est += 10
    elif soil == "Alluvial": yield_est += 8
    elif soil == "Red Loamy": yield_est -= 2
    
    # Adjust for Variety
    if variety == "Co 86032": yield_est += 12 # High yielding
    elif variety == "CoM 0265": yield_est += 10
    
    # Adjust for Season (Adsali is longest duration -> highest yield)
    if season == "Adsali": yield_est += 20
    elif season == "Pre-seasonal": yield_est += 10
    elif season == "Suru": yield_est += 0
    elif season == "Ratoon": yield_est -= 5 # Usually lower
    
    # Random variation
    yield_est += np.random.normal(0, 5)
    
    # Clip to realistic bounds (20 to 120 tons/acre)
    yield_est = max(20, min(120, yield_est))
    
    data.append([
        taluka, season, variety, soil, irrigation, 
        rainfall, temperature, humidity, round(yield_est, 2)
    ])

df = pd.DataFrame(data, columns=[
    "Taluka", "Season", "Variety", "Soil_Type", "Irrigation_Method",
    "Rainfall", "Temperature", "Humidity", "Yield"
])

print("Data Generated. Head:")
print(df.head())

# 3. Preprocessing
le_dict = {}
categorical_cols = ["Taluka", "Season", "Variety", "Soil_Type", "Irrigation_Method"]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

X = df.drop("Yield", axis=1)
y = df["Yield"]

# 4. Train Model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
print(f"Model R^2 Score: {score:.4f}")

# 5. Save Artifacts
with open("model_data.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "encoders": le_dict,
        "env_map": TALUKA_ENV_MAP
    }, f)

print("Model and data saved to model_data.pkl")
