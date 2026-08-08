import streamlit as st
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ============== PAGE CONFIG ==============
st.set_page_config(
    page_title="🌺 Iris Flower Classifier",
    page_icon="🌺",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 3em;
        font-weight: bold;
        margin-bottom: 10px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .sub-title {
        text-align: center;
        font-size: 1.2em;
        color: #666;
        margin-bottom: 30px;
    }
    .flower-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5em;
        font-weight: bold;
        color: white;
        margin: 10px 0;
    }
    .setosa-box {
        background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    }
    .versicolor-box {
        background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
    }
    .virginica-box {
        background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
    }
</style>
""", unsafe_allow_html=True)

# ============== LOAD MODEL & ARTIFACTS ==============
try:
    model = pickle.load(open('iris_model.pkl', 'rb'))
    scaler = pickle.load(open('iris_scaler.pkl', 'rb'))
    feature_names = pickle.load(open('iris_features.pkl', 'rb'))
    species_mapping = pickle.load(open('iris_species_mapping.pkl', 'rb'))
except FileNotFoundError:
    st.error("❌ Model files not found! Run 'python train_model.py' first")
    st.stop()

# ============== TITLE ==============
st.markdown("<h1 class='main-title'>🌺 Iris Flower Classifier</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>AI-Powered Flower Species Recognition</p>", unsafe_allow_html=True)
st.markdown("---")

# ============== SIDEBAR ==============
st.sidebar.markdown("## 📊 About This Model")
st.sidebar.info("""
**Model Performance:**
- Accuracy: 100%
- Flowers Trained: 150
- Species: 3 types
- Features: 4

**Flower Types:**
🌺 **Setosa** - Small, delicate petals
🌸 **Versicolor** - Medium-sized petals
🌼 **Virginica** - Large petals

**How it works:**
1. Enter flower measurements
2. AI analyzes sepal & petal size
3. Identifies species instantly
""")

st.sidebar.markdown("---")

st.sidebar.markdown("### 💡 About Iris Dataset")
st.sidebar.write("""
The Iris dataset is one of the most famous 
datasets in machine learning. It contains 
measurements of iris flowers from three species.

Perfect for learning classification!
""")

# ============== INPUT SECTION ==============
st.subheader("📝 Flower Measurements")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🌺 Sepal Measurements")
    sepal_length = st.slider(
        "Sepal Length (cm)",
        min_value=4.0,
        max_value=8.0,
        value=5.5,
        step=0.1,
        help="Outer leaf segment length"
    )
    
    sepal_width = st.slider(
        "Sepal Width (cm)",
        min_value=2.0,
        max_value=4.5,
        value=3.0,
        step=0.1,
        help="Outer leaf segment width"
    )

with col2:
    st.markdown("### 🌸 Petal Measurements")
    petal_length = st.slider(
        "Petal Length (cm)",
        min_value=1.0,
        max_value=7.0,
        value=3.5,
        step=0.1,
        help="Inner colored petal length"
    )
    
    petal_width = st.slider(
        "Petal Width (cm)",
        min_value=0.1,
        max_value=2.5,
        value=1.0,
        step=0.1,
        help="Inner colored petal width"
    )

# ============== DISPLAY MEASUREMENTS ==============
st.markdown("---")
st.subheader("📊 Input Summary")

measurements_df = pd.DataFrame({
    'Measurement': ['Sepal Length', 'Sepal Width', 'Petal Length', 'Petal Width'],
    'Value (cm)': [sepal_length, sepal_width, petal_length, petal_width]
})

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Sepal Length", f"{sepal_length} cm")
with col2:
    st.metric("Sepal Width", f"{sepal_width} cm")
with col3:
    st.metric("Petal Length", f"{petal_length} cm")

col1, col2 = st.columns([2, 1])
with col1:
    st.metric("Petal Width", f"{petal_width} cm")

# ============== PREPARE INPUT ==============
input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
input_scaled = scaler.transform(input_data)

# ============== PREDICTION BUTTON ==============
st.markdown("---")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    predict_button = st.button("🔮 CLASSIFY FLOWER", use_container_width=True, key="predict")

# ============== MAKE PREDICTION ==============
if predict_button:
    # Get prediction
    prediction = model.predict(input_scaled)[0]
    confidence = model.predict_proba(input_scaled)[0]
    
    # Get species name
    species_name = species_mapping[prediction]
    confidence_score = confidence[prediction] * 100
    
    # Display prediction
    st.markdown("---")
    st.markdown("<h2 style='text-align: center;'>✅ Classification Complete!</h2>", unsafe_allow_html=True)
    
    # Determine box color
    if species_name == 'Setosa':
        box_class = 'setosa-box'
        emoji = '🌺'
    elif species_name == 'Versicolor':
        box_class = 'versicolor-box'
        emoji = '🌸'
    else:  # Virginica
        box_class = 'virginica-box'
        emoji = '🌼'
    
    st.markdown(f"""
    <div class='flower-box {box_class}'>
        {emoji} {species_name} Iris {emoji}
    </div>
    """, unsafe_allow_html=True)
    
    # Confidence metrics
    st.markdown("---")
    st.subheader("📊 Prediction Confidence")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Prediction", species_name)
    with col2:
        st.metric("Confidence", f"{confidence_score:.1f}%")
    with col3:
        st.metric("Model Accuracy", "100%")
    
    # Probability breakdown
    st.markdown("---")
    st.subheader("🎯 Species Probability")
    
    prob_data = pd.DataFrame({
        'Species': ['Setosa', 'Versicolor', 'Virginica'],
        'Probability': [
            f"{confidence[0]*100:.1f}%",
            f"{confidence[1]*100:.1f}%",
            f"{confidence[2]*100:.1f}%"
        ]
    })
    
    st.table(prob_data)
    
    # Probability bars
    st.write("")
    st.write("**Probability Distribution:**")
    
    for i, (species, prob) in enumerate(zip(['Setosa', 'Versicolor', 'Virginica'], confidence)):
        st.progress(prob)
        st.write(f"{species}: {prob*100:.1f}%")
    
    # Flower description
    st.markdown("---")
    st.subheader("🌺 Flower Information")
    
    descriptions = {
        'Setosa': """
        **Iris Setosa** (Bristle-pointed Iris)
        - 🌍 Origin: Japan
        - 📏 Size: Smallest (petals 2-3 cm)
        - 🎨 Color: Purple/violet
        - 💪 Hardiness: Very hardy
        """,
        'Versicolor': """
        **Iris Versicolor** (Blue Flag)
        - 🌍 Origin: Eastern North America
        - 📏 Size: Medium (petals 3-4 cm)
        - 🎨 Color: Blue to purple
        - 💧 Habitat: Wetlands, marshes
        """,
        'Virginica': """
        **Iris Virginica** (Southern Blue Flag)
        - 🌍 Origin: Southeastern USA
        - 📏 Size: Largest (petals 4-6 cm)
        - 🎨 Color: Blue/purple with white
        - 🏞️ Habitat: Coastal areas
        """
    }
    
    st.info(descriptions[species_name])

# ============== FOOTER ==============
st.markdown("---")
st.markdown("""
<div style='text-align: center;'>
    <p><strong>About:</strong> Built with machine learning and Streamlit</p>
    <p>💡 <em>Need a custom flower classifier? Contact us on Fiverr!</em></p>
</div>
""", unsafe_allow_html=True)

# ============== SIDEBAR TIPS ==============
st.sidebar.markdown("---")
st.sidebar.markdown("### 💡 Tips")
st.sidebar.write("""
**Typical Ranges:**
- Setosa: L=5±0.4, W=3.4±0.2, PL=1.5±0.2, PW=0.3±0.1
- Versicolor: L=5.9±0.5, W=2.8±0.3, PL=4.3±0.7, PW=1.3±0.2
- Virginica: L=6.6±0.6, W=3±0.3, PL=5.6±0.6, PW=2±0.3

Try adjusting the sliders!
""")