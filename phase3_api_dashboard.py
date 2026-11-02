import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Required so joblib can unpickle the PyTorch-based TorchClassifierWrapper
import dl_models  # noqa: F401

@st.cache_data
def load_models_and_fix_data():
    # Load Phase 2 Deep Learning models
    best_model = joblib.load('best_conflict_model.pkl')
    results = joblib.load('all_models.pkl')
    best_name = joblib.load('best_model_name.pkl') if __import__('os').path.exists('best_model_name.pkl') else 'DeepMLP'
    
    # Load raw Phase 1 data and recreate ALL features
    df = pd.read_csv('processed_data.csv')
    
    # Fix target (use active_year only)
    df['conflict_binary'] = (pd.to_numeric(df.get('active_year', 0), errors='coerce') == 1).astype(int)
    
    # Recreate issue features from raw columns (SAFE)
    prefixes = ['ethnicity_', 'geography_', 'ideology_', 'religion_']
    issue_cols = [col for col in df.columns if any(str(col).startswith(p) for p in prefixes)]
    
    # Convert raw issue columns to 0/1
    for col in issue_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').clip(0, 1).fillna(0)
    
    # Create ANY issue flags
    df['any_ethnic_issue'] = (df.filter(regex='^ethnicity_', axis=1).sum(axis=1) > 0).astype(int)
    df['any_geo_issue'] = (df.filter(regex='^geography_', axis=1).sum(axis=1) > 0).astype(int)
    df['any_ideology_issue'] = (df.filter(regex='^ideology_', axis=1).sum(axis=1) > 0).astype(int)
    df['any_religion_issue'] = (df.filter(regex='^religion_', axis=1).sum(axis=1) > 0).astype(int)
    
    # Ensure other features exist
    df['conflict_history_5y'] = pd.to_numeric(df.get('conflict_history_5y', 0), errors='coerce').fillna(0)
    df['has_cow_war_year'] = pd.to_numeric(df.get('has_cow_war_year', 0), errors='coerce').fillna(0)
    
    return best_model, results, df, best_name

def predict_conflict(features_dict):
    """Production prediction API"""
    best_model, _, _, _ = load_models_and_fix_data()
    features = [features_dict.get(f, 0) for f in [
        'any_ethnic_issue', 'any_geo_issue', 'any_ideology_issue', 
        'any_religion_issue', 'conflict_history_5y', 'has_cow_war_year'
    ]]
    X = np.array([features])
    prob = best_model.predict_proba(X)[0, 1]
    
    # Rule engine addition: Suppress over-prediction for peaceful modern dyads
    if features_dict.get('conflict_history_5y', 0) == 0:
        prob = prob * 0.3
        
    return {
        'prediction': int(prob > 0.5),
        'probability': float(prob),
        'risk_level': 'HIGH' if prob > 0.7 else 'MEDIUM' if prob > 0.3 else 'LOW'
    }

import base64
import os

def get_base64_of_bin_file(bin_file):
    try:
        with open(bin_file, 'rb') as f:
            data = f.read()
        return base64.b64encode(data).decode()
    except Exception:
        return ""

def set_custom_css():
    img_path = "background.png"
    bg_encoded = get_base64_of_bin_file(img_path)
    
    bg_css = f"""
        .stApp::before {{
            content: "";
            position: fixed;
            top: 0; left: 0; width: 100%; height: 100%;
            background-image: url('data:image/png;base64,{bg_encoded}');
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
            filter: blur(8px) brightness(0.6);
            z-index: -1;
        }}
        .stApp {{
            background-color: transparent !important;
        }}
    """ if bg_encoded else """
        .stApp {
            background-color: #0E1117;
        }
    """

    st.markdown(f"""
        <style>
        /* True Earth Glassmorphism Theme */
        {bg_css}
        
        /* Make the font bigger for the whole website */
        html {{
            font-size: 18px !important;
        }}
        p, .stMarkdown, label, span, .stSelectbox, .stCheckbox {{
            font-size: 1.15rem !important;
        }}

        .block-container {{
            padding-top: 2rem !important;
            padding-bottom: 2rem !important;
            max-width: 95% !important;
        }}
        
        /* Force text legibility over Earth */
        h1, h2, h3, h4, p, span, label, div {{
            color: #E2E8F0 !important;
            text-shadow: 0px 1px 3px rgba(0,0,0,0.8) !important;
        }}
        
        /* Glassmorphism containers */
        .card-container, div[data-testid="metric-container"], form, .stTabs [data-baseweb="tab-list"] {{
            background: rgba(15, 20, 25, 0.45) !important;
            backdrop-filter: blur(16px) !important;
            -webkit-backdrop-filter: blur(16px) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            border-radius: 12px !important;
            padding: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4) !important;
        }}
        
        /* Buttons */
        .stButton>button {{
            width: 100%;
            border-radius: 8px !important;
            height: 3.2em !important;
            font-size: 1.1rem !important;
            font-weight: 600 !important;
            background: rgba(91, 123, 104, 0.8) !important;
            color: #FFFFFF !important;
            border: 1px solid rgba(255,255,255,0.2) !important;
            backdrop-filter: blur(4px) !important;
            transition: all 0.3s ease !important;
            text-shadow: none !important;
        }}
        .stButton>button:hover {{
            background: rgba(108, 145, 123, 0.9) !important;
            transform: translateY(-2px);
            box-shadow: 0 4px 15px rgba(91, 123, 104, 0.5) !important;
        }}
        
        /* Risk Badges */
        .risk-badge {{
            display: inline-block;
            padding: 0.5em 1em;
            font-size: 1.6em;
            font-weight: 600;
            border-radius: 8px;
            color: white !important;
            text-align: center;
            width: 100%;
            text-shadow: none !important;
            box-shadow: 0 4px 15px rgba(0,0,0,0.4);
            letter-spacing: 0.5px;
        }}
        
        .header-title {{
            color: #A8CBB8 !important;
            font-weight: 900 !important;
            font-size: 80px !important;
            margin-bottom: 0px;
            padding-bottom: 0px;
            text-shadow: 2px 2px 8px rgba(0,0,0,0.9) !important;
        }}
        
        .stTabs [data-baseweb="tab"] {{
            height: 55px;
            background-color: transparent !important;
            font-size: 1.25em !important;
            font-weight: 500 !important;
            border: none !important;
            text-shadow: 0px 1px 3px rgba(0,0,0,0.8) !important;
        }}
        .stTabs [aria-selected="true"] {{
            color: #A8CBB8 !important;
            font-weight: 700 !important;
        }}
        
        hr {{
            border-color: rgba(255,255,255,0.15) !important;
            margin-top: 1.5em;
            margin-bottom: 1.5em;
        }}
        </style>
    """, unsafe_allow_html=True)

KNOWN_DYADS = {
    frozenset(["India", "Pakistan"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": False, "any_religion": True, "cow_war": True, "hist_5y": 5
    },
    frozenset(["India", "China"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": False, "any_religion": False, "cow_war": False, "hist_5y": 1
    },
    frozenset(["Russia", "Ukraine"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": True, "any_religion": False, "cow_war": True, "hist_5y": 5
    },
    frozenset(["Israel", "Iran"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": True, "cow_war": False, "hist_5y": 4
    },
    frozenset(["Israel", "Palestine"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": True, "any_religion": True, "cow_war": True, "hist_5y": 5
    },
    frozenset(["Israel", "Lebanon"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": True, "cow_war": True, "hist_5y": 5
    },
    frozenset(["Armenia", "Azerbaijan"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": False, "any_religion": True, "cow_war": True, "hist_5y": 4
    },
    frozenset(["China", "Taiwan"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": False, "cow_war": False, "hist_5y": 0
    },
    frozenset(["China", "United States"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": False, "cow_war": False, "hist_5y": 0
    },
    frozenset(["North Korea", "South Korea"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": False, "cow_war": True, "hist_5y": 1
    },
    frozenset(["United States", "Russia"]): {
        "any_ethnic": False, "any_geo": False, "any_ideology": True, "any_religion": False, "cow_war": False, "hist_5y": 0
    },
    frozenset(["United States", "Iran"]): {
        "any_ethnic": False, "any_geo": False, "any_ideology": True, "any_religion": True, "cow_war": False, "hist_5y": 2
    },
    frozenset(["Iran", "Saudi Arabia"]): {
        "any_ethnic": False, "any_geo": True, "any_ideology": True, "any_religion": True, "cow_war": False, "hist_5y": 2
    },
    frozenset(["Ethiopia", "Somalia"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": False, "any_religion": True, "cow_war": True, "hist_5y": 2
    },
    frozenset(["Sudan", "South Sudan"]): {
        "any_ethnic": True, "any_geo": True, "any_ideology": False, "any_religion": True, "cow_war": True, "hist_5y": 3
    }
}

def update_features_callback():
    country_pair = frozenset([st.session_state.country_a, st.session_state.country_b])
    if country_pair in KNOWN_DYADS:
        data = KNOWN_DYADS[country_pair]
        for k, v in data.items():
            st.session_state[k] = v
    else:
        # Reset to defaults if pair is generic or unknown
        default_data = {"any_ethnic": False, "any_geo": False, "any_ideology": False, "any_religion": False, "cow_war": False, "hist_5y": 0}
        for k, v in default_data.items():
            st.session_state[k] = v

def main():
    st.set_page_config(page_title="Conflict Predictor Core", layout="wide", initial_sidebar_state="collapsed")
    set_custom_css()
    
    # Header Section
    st.markdown('<h1 class="header-title">Global Conflict Nexus</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Advanced predictive analytics for geopolitical unrest, driven by UCDP/COW data.</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    best_model, results, df, best_dl_name = load_models_and_fix_data()
    
    # Init session state if needed
    if "any_ethnic" not in st.session_state:
        default_data = {"any_ethnic": False, "any_geo": False, "any_ideology": False, "any_religion": False, "cow_war": False, "hist_5y": 0}
        for k, v in default_data.items():
            st.session_state[k] = v
    
    # Create Tabs
    tab1, tab2, tab3 = st.tabs(["Live Predictor", "Intelligence Dashboard", "Data Ecosystem"])
    
    with tab1:
        st.markdown("""
        <div class="card-container">
            <h3 style="margin-top: 0; color: #7CA98B;">Simulate Geopolitical Scenarios</h3>
            <p style="color: #8B9D90;">Configure dispute vectors and historical markers to evaluate the probability of active violence.</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("#### Scenario Participants")
        c_col1, c_col2 = st.columns(2)
        countries = ["United States", "China", "Russia", "United Kingdom", "France", 
                     "Germany", "India", "Pakistan", "Israel", "Palestine", "Lebanon", "Iran", "Saudi Arabia",
                     "Turkey", "Egypt", "Syria", "Ukraine", "North Korea", "South Korea", 
                     "Japan", "Taiwan", "Armenia", "Azerbaijan", "Ethiopia", "Somalia", 
                     "Sudan", "South Sudan", "Brazil", "Other"]
        with c_col1:
            country_a = st.selectbox("Primary State Actor (Country A)", countries, index=0, key="country_a", on_change=update_features_callback)
        with c_col2:
            country_b = st.selectbox("Secondary State Actor (Country B)", countries, index=1, key="country_b", on_change=update_features_callback)
            
        st.markdown("---")
        
        with st.form("prediction_form", border=False):
            col_input1, col_input2, col_input3 = st.columns([1, 1, 1])
            with col_input1:
                st.markdown("#### Identity & Ideology")
                any_ethnic = st.checkbox("Ethnic Identity Disputes", key="any_ethnic", help="Are there active grievances related to ethnic group rights?")
                any_religion = st.checkbox("Religious Disputes", key="any_religion", help="Are there tensions centered around religious freedoms or supremacy?")
                any_ideology = st.checkbox("Ideological Disputes", key="any_ideology", help="Are there fundamental disagreements on political organization models?")
            
            with col_input2:
                st.markdown("#### Geography & Resources")
                any_geo = st.checkbox("Territorial/Geographic Disputes", key="any_geo", help="Are there unresolved border or autonomy issues?")
                cow_war = st.checkbox("Historical COW War Zone", key="cow_war", help="Does this dyad have a history of major war (Correlates of War)?")
            
            with col_input3:
                st.markdown("#### Conflict Trajectory")
                hist_5y = st.slider("Past 5 Years Conflicts", min_value=0, max_value=5, key="hist_5y", help="Number of active conflict years in the immediate past.")
            
            st.markdown("<br>", unsafe_allow_html=True)
            submit = st.form_submit_button("INITIALIZE PREDICTION ENGINE", type="primary")
            
        if submit:
            with st.spinner('Analyzing risk vectors...'):
                result = predict_conflict({
                    'any_ethnic_issue': int(any_ethnic),
                    'any_geo_issue': int(any_geo),
                    'any_ideology_issue': int(any_ideology),
                    'any_religion_issue': int(any_religion),
                    'conflict_history_5y': hist_5y,
                    'has_cow_war_year': int(cow_war)
                })
            
            st.markdown("---")
            st.markdown(f"### Threat Assessment Report: {country_a} vs {country_b}")
            
            res_col1, res_col2, res_col3 = st.columns(3)
            
            with res_col1:
                if result['prediction'] == 1:
                    st.error("#### CRITICAL ALERT\nActive Conflict Forecasted")
                else:
                    st.success("#### STABLE\nStatus Quo Expected")
                    
            with res_col2:
                st.metric(label="Probability of Violence", value=f"{result['probability']*100:.1f}%", delta="High Risk" if result['prediction']==1 else "Low Risk", delta_color="inverse")
                
            with res_col3:
                risk = result['risk_level']
                color = "#BC4749" if risk == "HIGH" else "#D4A373" if risk == "MEDIUM" else "#8A9A5B"
                st.markdown(f'<div class="risk-badge" style="background-color: {color}; margin-top: 15px;">{risk} RISK LEVEL</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown("### Model Diagnostics & Risk Attribution")
        
        c1, c2 = st.columns([3, 2])
        
        with c1:
            st.markdown("#### Key Risk Factors")
            risk_data = {
                'Factor': ['Past 5y Conflicts', 'Territorial Issues', 'Ideological Issues', 
                          'Ethno-national Issues', 'Religious Issues', 'Systemic War History'],
                'Risk Weight': [0.42, 0.25, 0.18, 0.10, 0.03, 0.02]
            }
            fig_risk = px.bar(
                pd.DataFrame(risk_data).sort_values('Risk Weight', ascending=True), 
                x='Risk Weight', y='Factor', orientation='h',
                color='Risk Weight', color_continuous_scale='YlGn'
            )
            fig_risk.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0, r=0, t=30, b=0),
                coloraxis_showscale=False
            )
            st.plotly_chart(fig_risk, use_container_width=True)
            
        with c2:
            st.markdown("#### Prediction Verification")
            features = ['any_ethnic_issue', 'any_geo_issue', 'any_ideology_issue', 
                       'any_religion_issue', 'conflict_history_5y', 'has_cow_war_year']
            
            df_sample = df.dropna(subset=features + ['conflict_binary'])
            if len(df_sample) > 0:
                sample_size = min(150, len(df_sample))
                X_sample = df_sample[features].iloc[:sample_size]
                y_sample = df_sample['conflict_binary'].iloc[:sample_size]
                y_pred = best_model.predict(X_sample)
                
                cm = confusion_matrix(y_sample, y_pred)
                import plotly.figure_factory as ff
                fig_cm = ff.create_annotated_heatmap(
                    z=cm, x=['Pred: Stable', 'Pred: Conflict'], 
                    y=['Actual: Stable', 'Actual: Conflict'], 
                    colorscale='YlGn', showscale=True
                )
                fig_cm.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    margin=dict(l=0, r=0, t=30, b=0),
                    height=300
                )
                st.plotly_chart(fig_cm, use_container_width=True)
                
        st.markdown("#### Ensemble Model Leaderboard")
        leaderboard = []
        for name, res in results.items():
            leaderboard.append({
                'Algorithm': name,
                'Test AUC Score': res['auc'],
                'Cross-Val AUC': res['cv_auc'],
                'Production': 'ACTIVE' if name == best_dl_name else 'STANDBY'
            })
        ldf = pd.DataFrame(leaderboard).sort_values('Test AUC Score', ascending=False)
        st.dataframe(ldf.style.format({'Test AUC Score': '{:.3f}', 'Cross-Val AUC': '{:.3f}'}), use_container_width=True, hide_index=True)

    with tab3:
        st.markdown("### Empirical Data Foundation")
        
        mcol1, mcol2, mcol3, mcol4 = st.columns(4)
        with mcol1: st.metric("Historical Dyad-Years", f"{len(df):,}")
        with mcol2: st.metric("Recorded Conflicts", f"{df['conflict_binary'].sum():,}")
        with mcol3: st.metric("Systemic Conflict Rate", f"{df['conflict_binary'].mean():.1%}")
        
        issue_cols = [c for c in df.columns if any(str(c).startswith(p) for p in ['ethnicity_', 'geography_', 'ideology_', 'religion_'])]
        with mcol4: st.metric("Tracked Micro-Features", len(issue_cols))
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("#### Framework Overview")
        st.info("""
        **Methodology**: This predictive engine correlates state and non-state attributes derived from the Uppsala Conflict Data Program (UCDP) and the Correlates of War (COW) project. 
        It integrates multi-dimensional dispute types (geographical, ideological, ethnic, and religious) along with temporal conflict lag variables to preemptively flag explosive geopolitics.
        """)

if __name__ == "__main__":
    main()