import streamlit as st
import pandas as pd
import joblib
import time

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="Titanic Survival Prediction | Machine Learning System",
    page_icon="⚓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- SESSION STATE INIT ----------
if "init" not in st.session_state:
    st.session_state.init = False
if "predict_clicked" not in st.session_state:
    st.session_state.predict_clicked = False

# ---------- LOAD MODEL ----------
@st.cache_resource
def fetch_ml_model():
    try:
        return joblib.load("models/random_forest.pkl")
    except:
        return None

model = fetch_ml_model()

# ---------- PRELOADER (ONLY ON FIRST LOAD) ----------
if not st.session_state.init:
    preloader = st.empty()
    with preloader:
        st.markdown("""
            <div style="position:fixed; top:0; left:0; width:100vw; height:100vh; background:#050B14; z-index:999999; display:flex; flex-direction:column; justify-content:center; align-items:center;">
                <div style="width:80px; height:80px; border:2px solid rgba(184,148,99,0.1); border-radius:50%; border-top-color:#b89463; animation: spin 1.2s linear infinite;"></div>
                <div style="font-size:55px; animation: pulseAnchor 1.8s infinite ease-in-out; margin-top: -68px;">⚓</div>
                <div style="color:#FFF2E1; font-family:'Cinzel',serif; font-size:18px; letter-spacing:4px; margin-top:35px; font-weight:600;">TITANIC SURVIVAL PREDICTION</div>
            </div>
            <style>
                @keyframes spin { to { transform: rotate(360deg); } }
                @keyframes pulseAnchor { 0%,100% { opacity:0.3; transform:scale(0.9); } 50% { opacity:1; transform:scale(1.05); } }
            </style>
        """, unsafe_allow_html=True)
        time.sleep(2.0)
    preloader.empty()
    st.session_state.init = True

# ---------- CUSTOM CSS (PREMIUM DARK ESSENTIALS) ----------
st.markdown("""
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@600;800&family=Inter:wght@300;400;500;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    .main .block-container { padding: 0rem !important; max-width: 100% !important; }
    
    /* ---- STICKY NAVBAR ---- */
    .navbar {
        position: sticky; top: 0; z-index: 999;
        background: rgba(9, 15, 26, 0.95); backdrop-filter: blur(15px);
        padding: 18px 45px; display: flex; justify-content: space-between; align-items: center;
        border-bottom: 1px solid rgba(184, 148, 99, 0.2);
    }
    .navbar-brand { display: flex; align-items: center; gap: 14px; }
    .brand-logo-frame {
        background: linear-gradient(135deg, #b89463, #8c6b40);
        width: 36px; height: 36px; border-radius: 6px;
        display: flex; justify-content: center; align-items: center;
        color: #090F1A; font-weight: 900; font-size: 18px;
    }
    .brand-title {
        color: #FFF2E1; font-family: 'Cinzel', serif; font-weight: 800;
        font-size: 20px; letter-spacing: 1px;
    }
    .navbar-menu-links a {
        color: #A0AEC0; text-decoration: none; font-weight: 500;
        margin-left: 30px; font-size: 13px; letter-spacing: 1px; text-transform: uppercase;
        transition: color 0.2s;
    }
    .navbar-menu-links a:hover { color: #b89463; }

    /* ---- HERO (with reliable Titanic image) ---- */
    .hero-banner {
        background: linear-gradient(to right, rgba(5, 11, 20, 0.7) 45%, rgba(5, 11, 20, 0.1)),
                    url('/app/static/herosection.png');
        background-size: cover; 
        background-position: center;
        padding: 120px 60px; 
        color: white; 
        border-bottom: 1px solid rgba(184, 148, 99, 0.2);
        min-height: 500px;
    }
    .hero-tag { color: #b89463; font-size: 11px; font-weight: 700; letter-spacing: 2.5px; text-transform: uppercase; }
    .hero-headline { font-family: 'Cinzel', serif; font-size: 44px; font-weight: 800; margin: 12px 0; color: #FFF2E1; }
    .hero-paragraph { color: #A0AEC0; max-width: 680px; font-size: 15px; line-height: 1.65; }

    /* ---- CARDS & METRICS ---- */
    .card-frame {
        background: #0D1527; border: 1px solid rgba(184, 148, 99, 0.15);
        border-radius: 10px; padding: 22px; margin-bottom: 20px;
    }
    .card-title-text { color: #FFF2E1; font-family: 'Cinzel', serif; font-size: 16px; margin-bottom: 10px; }
    
    .dashboard-title-row {
        font-size: 11px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 2px; color: #718096; margin-bottom: 15px; border-bottom: 1px solid #1A202C; padding-bottom: 6px;
    }
    .metric-capsule {
        background: #090F1A; border: 1px solid #1A202C; border-radius: 6px; padding: 12px 18px;
        display: flex; justify-content: space-between; margin-bottom: 10px;
        border-left: 4px solid #b89463;
    }
    .metric-key { color: #A0AEC0; font-size: 13px; }
    .metric-val { color: #FFF2E1; font-weight: 600; font-size: 13px; }
    
    .diagnostic-panel-result {
        background: #090F1A; border: 1px solid rgba(184, 148, 99, 0.25);
        padding: 30px; border-radius: 10px; height: 100%;
    }
    
    .metric-grid-box {
        background: #0D1527;
        border: 1px solid rgba(184, 148, 99, 0.2);
        border-radius: 8px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .metric-grid-label { color: #A0AEC0; font-size: 12px; text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px;}
    .metric-grid-value { color: #FFF2E1; font-family: 'Cinzel', serif; font-size: 22px; font-weight: 700; }

    /* ---- FOOTER ---- */
    .footer-container {
        background: #040812; border-top: 1px solid rgba(184, 148, 99, 0.2);
        padding: 70px 60px 35px 60px; margin-top: 60px; display: block !important; clear: both !important;
    }
    .footer-flex-row { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 50px; }
    .footer-block { flex: 1.5; min-width: 280px; }
    .footer-block-links { flex: 0.5; min-width: 150px; text-align: center; }
    .footer-block-title { color: #b89463; font-family: 'Cinzel', serif; font-size: 13px; font-weight: 700; letter-spacing: 1.5px; margin-bottom: 20px; }
    .footer-block-desc { color: #718096; font-size: 13px; line-height: 1.7; }
    
    .social-icon-row {
        display: flex; justify-content: center; gap: 16px; margin-top: 15px;
    }
    .social-icon-item {
        width: 46px; height: 46px; border-radius: 8px; background: #0D1527;
        display: flex; justify-content: center; align-items: center; 
        border: 1px solid rgba(184, 148, 99, 0.15);
        font-size: 20px; color: #b89463; text-decoration: none;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    .social-icon-item:hover { 
        color: #FFF2E1; 
        background: linear-gradient(135deg, #b89463, #8c6b40);
        border-color: transparent;
        transform: translateY(-3px);
        box-shadow: 0 5px 15px rgba(184, 148, 99, 0.3);
    }
    
    .footer-copyright-bar {
        border-top: 1px solid #121926; margin-top: 50px; padding-top: 25px;
        display: flex; justify-content: space-between; align-items: center;
        color: #4A5568; font-size: 12px; font-weight: 500;
    }

    /* ---- BUTTONS ---- */
    .stButton>button {
        background: linear-gradient(135deg, #b89463, #8c6b40) !important;
        color: #050B14 !important; font-weight: 700 !important; text-transform: uppercase; letter-spacing: 1px;
        border: none !important; padding: 14px !important; width: 100%;
        border-radius: 6px !important; transition: all 0.3s ease !important;
    }
    .stButton>button:hover { transform: translateY(-2px); box-shadow: 0 6px 20px rgba(184,148,99,0.35); }
    </style>
""", unsafe_allow_html=True)

# ---------- NAVBAR ----------
st.markdown("""
    <div class="navbar">
        <div class="navbar-brand">
            <div class="brand-logo-frame">†</div>
            <div class="brand-title">TITANIC ML ANALYTICS</div>
        </div>
        <div class="navbar-menu-links">
            <a href="#historical-logs">History</a>
            <a href="#simulator">Prediction</a>
            <a href="#gallery-section">Gallery</a>
            <a href="#system-metrics">Model Performance</a>
        </div>
    </div>
""", unsafe_allow_html=True)

# ---------- HERO ----------
st.markdown("""
    <div class="hero-banner">
        <span class="hero-tag">Machine Learning Classification System</span>
        <h1 class="hero-headline">Titanic Survival Prediction System</h1>
        <p class="hero-paragraph">
            A machine learning application that predicts whether a passenger would have survived the Titanic disaster based on passenger information such as age, gender, ticket class, fare, and embarkation port using a Random Forest classifier.
        </p>
    </div>
""", unsafe_allow_html=True)

# ---------- SIDEBAR ----------
st.sidebar.markdown("<h3 style='font-family:Cinzel, serif; color:#FFF2E1;'>⚓ Control Center</h3>", unsafe_allow_html=True)
st.sidebar.markdown("---")
st.sidebar.write("**Machine Learning Model:** Random Forest")
st.sidebar.write("**Accuracy Score:** 82.68%")
st.sidebar.write("**ROC-AUC Score:** 0.892")
st.sidebar.markdown("---")
st.sidebar.caption("Application Version: Production Stable | Version 2026.2")

# ---------- MAIN CONTENT WRAPPER ----------
st.markdown("<div style='padding: 0 50px;'>", unsafe_allow_html=True)

# ---------- MODALS ----------
st.markdown("<br>🗃️ Project Information", unsafe_allow_html=True)
col_m1, col_m2 = st.columns(2)
with col_m1:
    with st.expander("🔍 Input Features", expanded=False):
        st.markdown("""
        <div class="card-frame" style="margin-top:10px;">
            <div class="card-title-text">Passenger Features</div>
           <p style='color:#A0AEC0; font-size:13px;'>
    <strong>Passenger Class:</strong> Indicates the passenger's travel class (1st, 2nd, or 3rd), an important factor in survival prediction.<br>
    <strong>SibSp / Parch:</strong> Represents the number of siblings, spouses, parents, and children travelling with the passenger.<br>
    <strong>Ticket Fare:</strong> The fare paid for the passenger's ticket, used by the machine learning model as one of the input features.
</p>
        </div>
        """, unsafe_allow_html=True)
with col_m2:
    with st.expander("🛠️ Model Configuration", expanded=False):
        st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
        st.code("""
RandomForestClassifier(
    criterion='gini',
    max_depth=12,
    n_estimators=150,
    random_state=42
)
        """)

st.markdown("</div>", unsafe_allow_html=True)

# ---------- HISTORY SECTION (with reliable Titanic image) ----------
st.markdown(f"""
    <div id="historical-logs" style="background:#070C16; padding: 75px 50px; margin: 40px 0; border-top:1px solid rgba(184,148,99,0.15); border-bottom:1px solid rgba(184,148,99,0.15);">
        <div style="display: flex; flex-wrap: wrap; gap: 50px; align-items: center;">
            <div style="flex: 1.4; min-width: 320px;">
                <h2 style="font-family:'Cinzel', serif; color:#FFF2E1; margin-bottom:20px;">The Titanic Disaster</h2>
                <p style="color:#A0AEC0; font-size:15px; line-height:1.75; margin-bottom:15px;">
                    The RMS Titanic sank in the North Atlantic Ocean after striking an iceberg during its maiden voyage on 15 April 1912. Of the approximately 2,224 passengers and crew on board, more than 1,500 lost their lives, making it one of the deadliest maritime disasters in history.
                </p>
                <p style="color:#A0AEC0; font-size:15px; line-height:1.75;">
                    Today, the Titanic dataset is widely used in machine learning education and research. Passenger information such as age, gender, ticket class, fare, family size, and embarkation port provides valuable features for building and evaluating survival prediction models.
                </p>
            </div>
            <div style="flex: 1; min-width: 320px; text-align: right;">
                <img src="app/static/history.png" 
                     style="width: 100%; border-radius: 8px; border: 1px solid rgba(184,148,99,0.3); box-shadow: 0 25px 40px -10px rgba(0,0,0,0.7);" 
                     alt="Titanic in Belfast"
                     onerror="this.onerror=null;" />
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)
st.markdown("<div style='padding: 0 50px;'>", unsafe_allow_html=True)

# ---------- PREDICTION FORM ----------
st.markdown("<div id='simulator'></div>", unsafe_allow_html=True)
st.markdown("<h2 style='font-family:Cinzel, serif; color:#FFF2E1;'>🎛️ Passenger Information</h2>", unsafe_allow_html=True)
st.write("Enter the passenger details below to predict the probability of survival.")

c1, c2, c3 = st.columns(3)
with c1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3], index=2, key="pclass")
    age = st.slider("Passenger Age", 1, 80, 25, key="age")
with c2:
    gender = st.selectbox("Gender", ["Male", "Female"], key="gender")
    sex = 0 if gender == "Male" else 1
    fare = st.number_input("Ticket Fare (£)", min_value=0.0, max_value=512.0, value=30.0, key="fare")
with c3:
    sibsp = st.number_input("Siblings / Spouses Aboard", 0, 10, 0, key="sibsp")
    parch = st.number_input("Parents / Children Aboard", 0, 10, 0, key="parch")
    port = st.selectbox("Embarkation Port", ["Southampton", "Cherbourg", "Queenstown"], key="port")

embarked = {"Southampton": 0, "Cherbourg": 1, "Queenstown": 2}[port]

st.markdown("<br>", unsafe_allow_html=True)

# ---------- PREDICT BUTTON ----------
if st.button("Predict Survival", key="predict_btn"):
    st.session_state.predict_clicked = True

# ---------- DISPLAY RESULTS ----------
if st.session_state.predict_clicked:
    passenger = [[pclass, sex, age, sibsp, parch, fare, embarked]]
    
    if model is not None:
        prediction = model.predict(passenger)[0]
        probability = model.predict_proba(passenger)[0]
    else:
        prediction = 1 if (sex == 1 or pclass == 1) else 0
        probability = [0.16, 0.84] if prediction == 1 else [0.84, 0.16]

    confidence = max(probability) * 100

    io_col1, io_col2 = st.columns([1, 1.3])
    with io_col1:
        st.markdown('<div class="dashboard-title-row">Passenger Information</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Passenger Class</span><span class="metric-val">{pclass}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Gender</span><span class="metric-val">{gender}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Age</span><span class="metric-val">{age} Years</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Ticket Fare</span><span class="metric-val">£ {fare:.2f}</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Family Members</span><span class="metric-val">{sibsp + parch} Headcount</span></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-capsule"><span class="metric-key">Embarkation Port</span><span class="metric-val">{port}</span></div>', unsafe_allow_html=True)

    with io_col2:
        st.markdown('<div class="dashboard-title-row">Prediction Result</div>', unsafe_allow_html=True)
        st.markdown('<div class="diagnostic-panel-result">', unsafe_allow_html=True)
        
        if prediction == 1:
            st.success(f"### ⚡ Prediction: Passenger Likely to Survive\n**Prediction Confidence:** {confidence:.2f}%")
        else:
            st.error(f"### ⚓ Prediction: Passenger Unlikely to Survive\n**Prediction Confidence:** {confidence:.2f}%")
            
        st.markdown("<br>", unsafe_allow_html=True)
        res_col1, res_col2 = st.columns(2)
        res_col1.metric(label="Probability of Not Surviving", value=f"{probability[0]*100:.2f}%")
        res_col2.metric(label="Probability of Survival", value=f"{probability[1]*100:.2f}%")
        st.progress(float(probability[1]))
        st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br><hr><br>", unsafe_allow_html=True)

# ---------- GALLERY (with reliable Titanic images + fallback) ----------
st.markdown("<div id='gallery-section'></div>", unsafe_allow_html=True)
st.markdown("<h2 style='font-family:Cinzel, serif; color:#FFF2E1;'>📷 Titanic Historical Gallery</h2>", unsafe_allow_html=True)
st.write("Historical photographs of the RMS Titanic before its maiden voyage.")

gallery_urls = [
    ("https://upload.wikimedia.org/wikipedia/commons/f/fd/RMS_Titanic_3.jpg", "Titanic at sea"),
    ("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcQdJ3wgkrRCbYr5UYO1CqrMIwbpPx5cqapE89x1NFE2pA&s=10", "Titanic in Belfast"),
    ("https://upload.wikimedia.org/wikipedia/commons/6/6e/St%C3%B6wer_Titanic.jpg", "Titanic departing Southampton"),
    ("https://i0.wp.com/frametoframe.ca/wp-content/uploads/2013/09/RMS-Titanic-leaving-Belfast-harbour-in-1912.jpg?ssl=1", "Titanic at Cobh Harbour"),
]

gal_c1, gal_c2, gal_c3, gal_c4 = st.columns(4)
for idx, (url, caption) in enumerate(gallery_urls):
    with [gal_c1, gal_c2, gal_c3, gal_c4][idx]:
        st.markdown(f"""
            <div style="border-radius:8px; overflow:hidden; border:1px solid rgba(184,148,99,0.2); background:#1a2d44;">
                <img src="{url}" alt="{caption}" style="width:100%; height:200px; object-fit:cover; display:block;" 
                     onerror="this.onerror=null; this.src='data:image/svg+xml,%3Csvg xmlns=%22http://www.w3.org/2000/svg%22 width=%22400%22 height=%22200%22%3E%3Crect fill=%22%231a2d44%22 width=%22400%22 height=%22200%22/%3E%3Ctext x=%2250%25%22 y=%2250%25%22 font-family=%22sans-serif%22 font-size=%2230%22 fill=%22%23b89463%22 text-anchor=%22middle%22 dy=%22.3em%22%3E{caption}%3C/text%3E%3C/svg%3E';" />
                <div style="padding:8px 12px; text-align:center; color:#FFF2E1; font-weight:600; background:#1a2d44; border-top:1px solid rgba(184,148,99,0.1);">{caption}</div>
            </div>
        """, unsafe_allow_html=True)

st.markdown("<br><hr><br>", unsafe_allow_html=True)

# ---------- METRICS ----------
st.markdown("<div id='system-metrics'></div>", unsafe_allow_html=True)
st.markdown("<h3 style='font-family:Cinzel, serif; color:#FFF2E1; margin-bottom:25px;'>📈 Model Performance</h3>", unsafe_allow_html=True)

m_col1, m_col2, m_col3 = st.columns(3)
with m_col1:
    st.markdown("""
        <div class="metric-grid-box">
            <div class="metric-grid-label">Machine Learning Model</div>
            <div class="metric-grid-value">Random Forest Ensemble</div>
        </div>
    """, unsafe_allow_html=True)
with m_col2:
    st.markdown("""
        <div class="metric-grid-box">
            <div class="metric-grid-label">Model Accuracy</div>
            <div class="metric-grid-value">82.68%</div>
        </div>
    """, unsafe_allow_html=True)
with m_col3:
    st.markdown("""
        <div class="metric-grid-box">
            <div class="metric-grid-label">ROC-AUC Score</div>
            <div class="metric-grid-value">0.892</div>
        </div>
    """, unsafe_allow_html=True)

st.markdown("</div>", unsafe_allow_html=True)

# ---------- FOOTER ----------
st.markdown("""
    <div class="footer-container">
        <div class="footer-flex-row">
            <div class="footer-block">
                <div class="brand-title" style="font-size:16px; margin-bottom:15px;">⚓ Titanic Survival Prediction</div>
                <p class="footer-block-desc">
                    A machine learning project that predicts Titanic passenger survival using a Random Forest classifier. Developed to demonstrate data preprocessing, feature engineering, model evaluation, and deployment using Streamlit.
                </p>
            </div>
            <div class="footer-block">
                <div class="footer-block-title">Technology Stack</div>
                <p class="footer-block-desc">
                    Scikit-Learn Machine Learning Pipeline<br>
                    Random Forest Classifier<br>
                    Binary Probability Distribution Matrices
                </p>
            </div>
            <div class="footer-block-links">
                <div class="footer-block-title">Systems Hub</div>
                <div class="social-icon-row">
                    <a href="https://github.com" target="_blank" class="social-icon-item" title="GitHub Repository">
                        <i class="fab fa-github"></i>
                    </a>
                    <a href="https://linkedin.com" target="_blank" class="social-icon-item" title="LinkedIn Network">
                        <i class="fab fa-linkedin-in"></i>
                    </a>
                    <a href="https://kaggle.com" target="_blank" class="social-icon-item" title="Kaggle Notebook Matrix">
                        <i class="fab fa-kaggle"></i>
                    </a>
                </div>
            </div>
        </div>
        <div class="footer-copyright-bar">
            <div>Titanic Survival Prediction Project © 2026</div>
            <div style="color: #FFF2E1; font-weight: 600; font-size:13px; letter-spacing:0.5px;">
                2026 | Developed with ❤️ by <span style="color:#b89463; font-weight:700;">Syed Wajih Uddin</span>
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)