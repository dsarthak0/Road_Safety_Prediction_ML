

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')


st.set_page_config(
    page_title="🚨 Road Accident Severity Predictor",
    page_icon="🚗",
    layout="wide"
)


st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #FF4B4B;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)


st.markdown('<div class="main-header">🚨 Road Accident Severity Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">AI-Powered System to Predict and Prevent Road Accidents 🛡️</div>', unsafe_allow_html=True)


st.sidebar.title("🧭 Navigation")
page = st.sidebar.radio("Go to", [
    "📊 Dataset Overview",
    "🔮 Make Predictions",
    "🗺️ GIS Visualization"
])

# Initialize session state
if 'models' not in st.session_state:
    st.session_state.models = {}
if 'encoders' not in st.session_state:
    st.session_state.encoders = {}
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'df' not in st.session_state:
    st.session_state.df = None
if 'feature_cols' not in st.session_state:
    st.session_state.feature_cols = []
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# Function to create sample data (for demo purposes)
@st.cache_data
def create_sample_data():
    """Create sample Indian road accident data"""
    np.random.seed(42)
    n_samples = 2000
    
    states = ['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Uttar Pradesh', 
              'Gujarat', 'Rajasthan', 'West Bengal', 'Kerala', 'Punjab']
    weather_conditions = ['Clear', 'Rainy', 'Foggy', 'Cloudy', 'Storm']
    road_types = ['Highway', 'State Highway', 'Urban Road', 'Rural Road', 'Expressway']
    vehicle_types = ['Car', 'Motorcycle', 'Bus', 'Truck', 'Auto Rickshaw', 'Bicycle']
    light_conditions = ['Daylight', 'Darkness - No Lighting', 'Darkness - Street Lights', 'Dusk/Dawn']
    severities = ['Minor', 'Serious', 'Fatal']
    
    data = {
        'State': np.random.choice(states, n_samples),
        'Latitude': np.random.uniform(8.0, 35.0, n_samples),
        'Longitude': np.random.uniform(68.0, 97.0, n_samples),
        'Weather_Condition': np.random.choice(weather_conditions, n_samples, p=[0.5, 0.2, 0.15, 0.1, 0.05]),
        'Light_Condition': np.random.choice(light_conditions, n_samples, p=[0.5, 0.2, 0.2, 0.1]),
        'Road_Type': np.random.choice(road_types, n_samples),
        'Vehicle_Type': np.random.choice(vehicle_types, n_samples),
        'Speed_Limit': np.random.choice([40, 50, 60, 80, 100, 120], n_samples),
        'Driver_Age': np.random.randint(18, 75, n_samples),
        'Hour_of_Day': np.random.randint(0, 24, n_samples),
        'Number_of_Vehicles': np.random.randint(1, 5, n_samples),
    }
    
    # Create target based on risk factors
    severity = []
    for i in range(n_samples):
        risk_score = 0
        if data['Weather_Condition'][i] in ['Rainy', 'Foggy', 'Storm']:
            risk_score += 2
        if data['Light_Condition'][i].startswith('Darkness'):
            risk_score += 2
        if data['Speed_Limit'][i] >= 80:
            risk_score += 2
        if data['Vehicle_Type'][i] in ['Motorcycle', 'Bicycle']:
            risk_score += 1
        if data['Driver_Age'][i] < 25 or data['Driver_Age'][i] > 60:
            risk_score += 1
        if data['Hour_of_Day'][i] >= 22 or data['Hour_of_Day'][i] <= 5:
            risk_score += 1
            
        if risk_score >= 5:
            severity.append('Fatal')
        elif risk_score >= 3:
            severity.append('Serious')
        else:
            severity.append('Minor')
    
    data['Accident_Severity'] = severity
    
    return pd.DataFrame(data)

# Function to train models automatically
def train_models_automatically(df):
    """Train models in the background without user interaction"""
    
    # Prepare data
    categorical_features = ['Weather_Condition', 'Light_Condition', 'Road_Type', 
                           'Vehicle_Type', 'State']
    numeric_features = ['Speed_Limit', 'Driver_Age', 'Hour_of_Day', 'Number_of_Vehicles']
    
    feature_cols = [col for col in categorical_features + numeric_features if col in df.columns]
    st.session_state.feature_cols = feature_cols
    
    X = df[feature_cols].copy()
    y = df['Accident_Severity'].copy()
    
    # Encode categorical features
    encoders = {}
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
    
    # Encode target
    le_target = LabelEncoder()
    y_encoded = le_target.fit_transform(y)
    encoders['target'] = le_target
    
    st.session_state.encoders = encoders
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    st.session_state.scaler = scaler
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    
    # Train Random Forest (best performing model)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    st.session_state.models['Random Forest'] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'y_test': y_test,
        'y_pred': y_pred
    }
    
    st.session_state.models_trained = True

# Function to load data
def load_data():
    st.sidebar.subheader("📁 Data Source")
    data_option = st.sidebar.radio("Choose data source:", ["Use Sample Data", "Upload CSV"])
    
    if data_option == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload your dataset (CSV)", type=['csv'])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            st.sidebar.success("✅ File uploaded successfully!")
            return df
        else:
            st.info("👆 Please upload a CSV file or use sample data")
            return None
    else:
        return create_sample_data()

# Load data
if st.session_state.df is None:
    st.session_state.df = load_data()

df = st.session_state.df

# Train models automatically when data is loaded
if df is not None and not st.session_state.models_trained:
    with st.spinner("🤖 Preparing AI models... Please wait"):
        train_models_automatically(df)

if df is not None:
    
    # PAGE 1: Dataset Overview
    if page == "📊 Dataset Overview":
        st.header("📊 Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Records", f"{len(df):,}")
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            severity_counts = df['Accident_Severity'].value_counts()
            st.metric("Fatal Accidents", severity_counts.get('Fatal', 0))
        with col4:
            st.metric("Serious Accidents", severity_counts.get('Serious', 0))
        
        st.subheader("📋 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        st.subheader("📊 Data Statistics")
        st.dataframe(df.describe(), use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🎯 Accident Severity Distribution")
            severity_counts = df['Accident_Severity'].value_counts()
            fig = px.pie(values=severity_counts.values, names=severity_counts.index,
                        title="Severity Distribution",
                        color_discrete_sequence=px.colors.sequential.RdBu)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🚗 Vehicle Type Distribution")
            vehicle_counts = df['Vehicle_Type'].value_counts().head(6)
            fig = px.bar(x=vehicle_counts.index, y=vehicle_counts.values,
                        labels={'x': 'Vehicle Type', 'y': 'Count'},
                        color=vehicle_counts.values,
                        color_continuous_scale='Reds')
            st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🌧️ Weather Impact on Severity")
            weather_severity = pd.crosstab(df['Weather_Condition'], df['Accident_Severity'])
            fig = px.bar(weather_severity, barmode='group',
                        labels={'value': 'Count', 'Weather_Condition': 'Weather'},
                        title="Accidents by Weather and Severity")
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("🕒 Hourly Accident Pattern")
            hourly = df.groupby('Hour_of_Day').size()
            fig = px.line(x=hourly.index, y=hourly.values,
                         labels={'x': 'Hour of Day', 'y': 'Number of Accidents'},
                         title="Accidents Throughout the Day")
            fig.update_traces(line_color='#FF4B4B', line_width=3)
            st.plotly_chart(fig, use_container_width=True)
        
        # Additional visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("💡 Light Conditions Impact")
            light_counts = df['Light_Condition'].value_counts()
            fig = px.bar(x=light_counts.index, y=light_counts.values,
                        labels={'x': 'Light Condition', 'y': 'Count'},
                        color=light_counts.values,
                        color_continuous_scale='Blues')
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("⚡ Speed Limit Distribution")
            speed_severity = pd.crosstab(df['Speed_Limit'], df['Accident_Severity'])
            fig = px.bar(speed_severity, barmode='group',
                        labels={'value': 'Count', 'Speed_Limit': 'Speed Limit (km/h)'},
                        title="Accidents by Speed Limit and Severity")
            st.plotly_chart(fig, use_container_width=True)
        
        # Age distribution
        st.subheader("👨‍🦰 Driver Age vs Accident Severity")
        fig = px.histogram(df, x='Driver_Age', color='Accident_Severity',
                          nbins=30,
                          labels={'Driver_Age': 'Driver Age', 'count': 'Number of Accidents'},
                          title="Age Distribution by Severity",
                          barmode='overlay',
                          opacity=0.7)
        st.plotly_chart(fig, use_container_width=True)
        
        # Road type analysis
        st.subheader("🛣️ Road Type Analysis")
        road_severity = pd.crosstab(df['Road_Type'], df['Accident_Severity'], normalize='index') * 100
        fig = px.bar(road_severity, barmode='stack',
                    labels={'value': 'Percentage (%)', 'Road_Type': 'Road Type'},
                    title="Severity Distribution by Road Type (%)")
        st.plotly_chart(fig, use_container_width=True)
    
    # PAGE 2: Make Predictions
    elif page == "🔮 Make Predictions":
        st.header("🔮 Make Predictions")
        
        if not st.session_state.models_trained:
            st.warning("⚠️ Models are still training. Please wait...")
        else:
            st.info("Enter accident details to predict severity")
            
            col1, col2, col3 = st.columns(3)
            
            input_data = {}
            
            with col1:
                if 'Weather_Condition' in st.session_state.feature_cols:
                    weather = st.selectbox("🌧️ Weather Condition", 
                                          ['Clear', 'Rainy', 'Foggy', 'Cloudy', 'Storm'])
                    input_data['Weather_Condition'] = weather
                
                if 'Road_Type' in st.session_state.feature_cols:
                    road = st.selectbox("🛣️ Road Type", 
                                       ['Highway', 'State Highway', 'Urban Road', 'Rural Road', 'Expressway'])
                    input_data['Road_Type'] = road
                
                if 'Vehicle_Type' in st.session_state.feature_cols:
                    vehicle = st.selectbox("🚗 Vehicle Type", 
                                          ['Car', 'Motorcycle', 'Bus', 'Truck', 'Auto Rickshaw', 'Bicycle'])
                    input_data['Vehicle_Type'] = vehicle
            
            with col2:
                if 'Light_Condition' in st.session_state.feature_cols:
                    light = st.selectbox("💡 Light Condition", 
                                        ['Daylight', 'Darkness - No Lighting', 'Darkness - Street Lights', 'Dusk/Dawn'])
                    input_data['Light_Condition'] = light
                
                if 'Speed_Limit' in st.session_state.feature_cols:
                    speed = st.selectbox("⚡ Speed Limit (km/h)", [40, 50, 60, 80, 100, 120])
                    input_data['Speed_Limit'] = speed
                
                if 'Driver_Age' in st.session_state.feature_cols:
                    age = st.number_input("👨‍🦰 Driver Age", 18, 90, 35)
                    input_data['Driver_Age'] = age
            
            with col3:
                if 'Hour_of_Day' in st.session_state.feature_cols:
                    hour = st.slider("🕒 Hour of Day", 0, 23, 12)
                    input_data['Hour_of_Day'] = hour
                
                if 'Number_of_Vehicles' in st.session_state.feature_cols:
                    num_vehicles = st.number_input("🚙 Number of Vehicles", 1, 10, 2)
                    input_data['Number_of_Vehicles'] = num_vehicles
                
                if 'State' in st.session_state.feature_cols:
                    state = st.selectbox("📍 State", 
                                        ['Maharashtra', 'Delhi', 'Karnataka', 'Tamil Nadu', 'Uttar Pradesh',
                                         'Gujarat', 'Rajasthan', 'West Bengal', 'Kerala', 'Punjab'])
                    input_data['State'] = state
            
            if st.button("🔮 Predict Severity", type="primary"):
                # Prepare input
                input_df = pd.DataFrame([input_data])
                
                # Encode categorical features
                for col in input_df.select_dtypes(include=['object']).columns:
                    if col in st.session_state.encoders:
                        le = st.session_state.encoders[col]
                        input_df[col] = le.transform(input_df[col])
                
                # Ensure all features are present
                for col in st.session_state.feature_cols:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                input_df = input_df[st.session_state.feature_cols]
                
                # Scale
                input_scaled = st.session_state.scaler.transform(input_df)
                
                # Predict using Random Forest
                model = st.session_state.models['Random Forest']['model']
                prediction = model.predict(input_scaled)[0]
                prediction_proba = model.predict_proba(input_scaled)[0]
                
                # Decode prediction
                le_target = st.session_state.encoders['target']
                severity = le_target.inverse_transform([prediction])[0]
                
                # Display result
                st.markdown("---")
                st.subheader("🎯 Prediction Result")
                
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    severity_colors = {'Minor': '🟢', 'Serious': '🟡', 'Fatal': '🔴'}
                    st.markdown(f"### {severity_colors.get(severity, '⚪')} **{severity}**")
                
                with col2:
                    st.write("**Confidence Levels:**")
                    for i, class_name in enumerate(le_target.classes_):
                        conf = prediction_proba[i] * 100
                        st.progress(prediction_proba[i], text=f"{class_name}: {conf:.2f}%")
                
                # Risk factors
                st.subheader("⚠️ Risk Factors Identified")
                risk_factors = []
                
                if weather in ['Rainy', 'Foggy', 'Storm']:
                    risk_factors.append(f"🌧️ Poor weather conditions: {weather}")
                if light in ['Darkness - No Lighting', 'Darkness - Street Lights']:
                    risk_factors.append(f"🌙 Low light conditions: {light}")
                if speed >= 80:
                    risk_factors.append(f"⚡ High speed limit: {speed} km/h")
                if vehicle in ['Motorcycle', 'Bicycle']:
                    risk_factors.append(f"🏍️ Vulnerable vehicle type: {vehicle}")
                if age < 25 or age > 60:
                    risk_factors.append(f"👤 Driver age: {age} years")
                if hour >= 22 or hour <= 5:
                    risk_factors.append(f"🕒 Late night/early morning: {hour}:00")
                
                if risk_factors:
                    for factor in risk_factors:
                        st.warning(factor)
                else:
                    st.success("✅ No major risk factors identified")
                
                # Recommendations
                st.subheader("💡 Safety Recommendations")
                
                if severity == 'Fatal' or severity == 'Serious':
                    st.error("⚠️ **HIGH RISK AREA DETECTED**")
                    recommendations = [
                        "🚨 Deploy additional traffic police presence",
                        "📷 Install speed cameras and surveillance",
                        "💡 Improve road lighting infrastructure",
                        "⚠️ Add warning signs and road markings",
                        "🚧 Consider traffic calming measures",
                        "📢 Conduct public awareness campaigns"
                    ]
                else:
                    recommendations = [
                        "✅ Continue regular monitoring",
                        "🚦 Maintain existing safety measures",
                        "📊 Regular safety audits recommended"
                    ]
                
                for rec in recommendations:
                    st.info(rec)
    
    # PAGE 3: GIS Visualization
    elif page == "🗺️ GIS Visualization":
        st.header("🗺️ GIS Visualization")
        
        st.info("Interactive map showing accident locations and severity")
        
        if 'Latitude' in df.columns and 'Longitude' in df.columns:
            # Filters
            col1, col2, col3 = st.columns(3)
            with col1:
                severity_filter = st.multiselect("Filter by Severity", 
                                                df['Accident_Severity'].unique(),
                                                default=df['Accident_Severity'].unique())
            with col2:
                if 'State' in df.columns:
                    state_filter = st.multiselect("Filter by State", 
                                                  df['State'].unique(),
                                                  default=df['State'].unique())
                else:
                    state_filter = None
            with col3:
                map_style = st.selectbox("Map Style", 
                                        ['open-street-map', 'carto-positron', 'carto-darkmatter'])
            
            # Filter data
            filtered_df = df[df['Accident_Severity'].isin(severity_filter)]
            if state_filter and 'State' in df.columns:
                filtered_df = filtered_df[filtered_df['State'].isin(state_filter)]
            
            # Sample data if too large
            if len(filtered_df) > 5000:
                st.warning(f"Displaying 5000 random samples from {len(filtered_df)} total accidents")
                filtered_df = filtered_df.sample(5000)
            
            # Color mapping
            color_map = {'Minor': 'green', 'Serious': 'orange', 'Fatal': 'red'}
            
            # Create map
            fig = px.scatter_mapbox(
                filtered_df,
                lat='Latitude',
                lon='Longitude',
                color='Accident_Severity',
                color_discrete_map=color_map,
                hover_data=['Weather_Condition', 'Road_Type', 'Vehicle_Type'] if all(col in filtered_df.columns for col in ['Weather_Condition', 'Road_Type', 'Vehicle_Type']) else None,
                zoom=4,
                height=600,
                title="Accident Locations by Severity"
            )
            
            fig.update_layout(mapbox_style=map_style)
            st.plotly_chart(fig, use_container_width=True)
            
            # Statistics by location
            if 'State' in df.columns:
                st.subheader("📊 State-wise Statistics")
                state_stats = filtered_df.groupby(['State', 'Accident_Severity']).size().unstack(fill_value=0)
                st.dataframe(state_stats, use_container_width=True)
                
                # State-wise bar chart
                st.subheader("📈 Top States by Accident Count")
                state_total = filtered_df['State'].value_counts().head(10)
                fig = px.bar(x=state_total.index, y=state_total.values,
                            labels={'x': 'State', 'y': 'Total Accidents'},
                            color=state_total.values,
                            color_continuous_scale='Reds')
                fig.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig, use_container_width=True)
                
                # Heatmap
                st.subheader("🔥 Accident Density Heatmap")
                fig = px.density_mapbox(
                    filtered_df,
                    lat='Latitude',
                    lon='Longitude',
                    radius=10,
                    zoom=4,
                    height=500,
                    title="High-Risk Area Identification"
                )
                fig.update_layout(mapbox_style=map_style)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("⚠️ Latitude and Longitude columns not found in the dataset")

else:
    st.warning("⚠️ Please load data to continue")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>🚨 <strong>Road Accident Severity Predictor</strong> 🚨</p>
        <p>Built with ❤️ using Streamlit, Scikit-learn, and Plotly</p>
        <p>📊 Helping authorities identify high-risk areas and take preventive action</p>
        <p style='font-size: 0.9em; margin-top: 10px;'>
            Model: Random Forest Classifier | Status: 
            <span style='color: #00ff00;'>●</span> Active
        </p>
    </div>
""", unsafe_allow_html=True)