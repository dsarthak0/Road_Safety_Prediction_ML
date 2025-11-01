# train_model.py
import pandas as pd
import folium
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

# --- 1. Load Dataset ---
df = pd.read_csv('AccidentsBig.csv', low_memory=False)

# --- 2. Rename Columns for Consistency ---
df.rename(columns={
    'longitude':'longitude',
    'latitude':'latitude',
    'Accident_Severity':'severity',
    'Weather_Conditions':'weather',
    'Road_Type':'road_type',
    'Date':'date_time'
}, inplace=True)

# --- 3. Drop rows with missing essential values ---
df = df.dropna(subset=['latitude', 'longitude', 'severity', 'weather', 'road_type', 'date_time'])

# --- 4. Preprocessing ---
df['datetime'] = pd.to_datetime(df['date_time'], errors='coerce')
df = df.dropna(subset=['datetime'])
df['hour'] = df['datetime'].dt.hour
df['day'] = df['datetime'].dt.dayofweek

# Encode categorical features
df['weather'] = df['weather'].map({'Clear':0, 'Rain':1, 'Fog':2, 'Other':3})
df['road_type'] = df['road_type'].astype('category').cat.codes

# --- 5. Features & Target ---
X = df[['hour','day','weather','road_type','latitude','longitude']]
y = df['severity']

# --- 6. Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 7. Train Random Forest ---
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, 'road_accident_model.joblib')
print("Trained model saved as 'road_accident_model.joblib'")

# --- 8. Predict severity for all data ---
df['predicted_severity'] = model.predict(X)

# --- 9. Spatial Analysis (DBSCAN clustering) ---
coords = df[['latitude','longitude']].values
db = DBSCAN(eps=0.01, min_samples=5).fit(coords)
df['cluster'] = db.labels_

# --- 10. Visualization ---
m = folium.Map(location=[df['latitude'].mean(), df['longitude'].mean()], zoom_start=6)
severity_color = {1:'blue', 2:'orange', 3:'red'}  # Adjust if your severity values are 1,2,3

for _, row in df.iterrows():
    folium.CircleMarker(
        [row['latitude'], row['longitude']],
        radius=5,
        color=severity_color.get(row['predicted_severity'], 'gray'),
        fill=True
    ).add_to(m)

m.save('india_accident_map.html')
print("Interactive map saved as 'india_accident_map.html'")
