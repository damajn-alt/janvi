import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --- STEP 1: UI CONFIGURATION ---
st.set_page_config(page_title="Marketing Predictor", page_icon="📈", layout="centered")

# --- STEP 2: DATA & MODEL (The Brain) ---
@st.cache_resource
def train_model():
    # Creating a dummy dataset for demonstration
    # Features: Age, Budget ($), Previous_Visits, Social_Media_Followers
    data = {
        'Age': np.random.randint(18, 65, 500),
        'Budget': np.random.randint(100, 5000, 500),
        'Prev_Visits': np.random.randint(0, 20, 500),
        'Social_Followers': np.random.randint(50, 10000, 500),
        'Success': np.random.randint(0, 2, 500) # 1 = Conversion, 0 = No Conversion
    }
    df = pd.DataFrame(data)

    X = df.drop('Success', axis=1)
    y = df['Success']

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    return model

model = train_model()

# --- STEP 3: WEB INTERFACE ---
st.title("🚀 Marketing Campaign Predictor")
st.write("Input your campaign details below to predict the likelihood of success.")

with st.container():
    st.subheader("Campaign Parameters")

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Target Audience Age", 18, 100, 25)
        budget = st.number_input("Ad Budget ($)", min_value=0, value=1000)

    with col2:
        visits = st.number_input("Previous Customer Visits", min_value=0, value=5)
        followers = st.number_input("Social Media Followers", min_value=0, value=1500)

# --- STEP 4: PREDICTION LOGIC ---
if st.button("Predict Result"):
    # Prepare input for model
    input_data = np.array([[age, budget, visits, followers]])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.divider()

    if prediction[0] == 1:
        st.success(f"### ✅ Likely to Succeed!")
        st.write(f"Confidence Score: **{probability*100:.1f}%**")
    else:
        st.error(f"### ❌ High Risk of Failure")
        st.write(f"Success Probability: **{probability*100:.1f}%**")

    # Add a simple chart for visual flair
    chart_data = pd.DataFrame({
        "Metric": ["Success Probability", "Risk"],
        "Value": [probability, 1 - probability]
    })
    st.bar_chart(chart_data.set_index("Metric"))
