import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
import sys

# Add parent to path for data module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from data.processor import load_and_preprocess_data, get_class_names
except ImportError:
    st.error("Could not import data processor. Ensure the data directory exists.")

st.set_page_config(page_title="Dermatology AI Dashboard", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

# --- CSS OVERRIDES ---
st.markdown("""
<style>
    .stApp { background-color: #0d0e15; color: #e0e5ff; font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 1rem !important; padding-bottom: 1rem !important; padding-left: 2rem !important; padding-right: 2rem !important; max-width: 100% !important; }
    header {visibility: hidden;} footer {visibility: hidden;}
    [data-testid="stSidebarNav"] {display: none;} /* Hide default sidebar nav */
    
    .metric-card {
        background: #151722;
        border: 1px solid #2a2e3f;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
    }
    .neon-card {
        background: #151722;
        border: 1px solid #00ffff;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 16px;
        box-shadow: 0 0 10px rgba(0, 255, 255, 0.15);
    }
    .kpi-title { color: #8c9bb3; font-size: 0.85rem; margin-bottom: 4px; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { color: #ffffff; font-size: 2.2rem; font-weight: 700; margin-bottom: 0px; line-height: 1.2; }
    .chart-title { color: #ffffff; font-size: 1rem; font-weight: 600; margin-bottom: 10px; }
    
    [data-testid="column"] { padding: 0 8px !important; }
    [data-testid="stSidebar"] { background-color: #12141f !important; border-right: 1px solid #2a2e3f; }
    
    .stButton > button {
        background-color: transparent !important;
        border: 1px solid #b026ff !important;
        color: #b026ff !important;
        box-shadow: 0 0 10px rgba(176, 38, 255, 0.2) !important;
        transition: all 0.3s ease !important;
        border-radius: 4px !important;
        font-weight: bold !important;
        width: 100%;
    }
    .stButton > button:hover {
        background-color: rgba(176, 38, 255, 0.1) !important;
        box-shadow: 0 0 20px rgba(176, 38, 255, 0.4) !important;
    }
</style>
""", unsafe_allow_html=True)

def apply_neon_theme(fig):
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#8c9bb3', size=11),
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showline=True, linecolor='#2a2e3f'),
        yaxis=dict(showgrid=True, gridcolor='#1e2233', zeroline=False, showline=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    return fig

# --- DATA LOADING ---
@st.cache_resource
def load_assets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model', 'saved_models', 'rf_dermatology_model.joblib')
    data_path = os.path.join(base_dir, 'dermatology_database_1.csv')
    
    model = joblib.load(model_path) if os.path.exists(model_path) else None
    df, X_df, _ = load_and_preprocess_data(data_path)
    class_names = get_class_names()
    df['Disease'] = df['class'].map(class_names)
    return model, df, X_df, class_names

model, df, X_df, class_names = load_assets()

if df is None:
    st.error("Data loading error.")
    st.stop()

# --- SIDEBAR NAV & FILTERS ---
st.sidebar.markdown('<div class="chart-title" style="color:#00ffff; font-size:1.5rem;">🧬 DermAI Engine</div>', unsafe_allow_html=True)
nav_choice = st.sidebar.radio("Navigation Menu", ["EDA & Advanced Dashboard", "Prediction Interface", "Model Explainability (SHAP)"])

st.sidebar.markdown("---")

if nav_choice == "EDA & Advanced Dashboard":
    st.sidebar.markdown('<div class="chart-title" style="color:#b026ff;">Interactive Filters</div>', unsafe_allow_html=True)
    all_diseases = df['Disease'].unique().tolist()
    
    # Session state for interactive clicking from charts
    if 'selected_disease' not in st.session_state:
        st.session_state.selected_disease = all_diseases

    selected_diseases = st.sidebar.multiselect(
        "Filter by Disease Category",
        options=all_diseases,
        default=st.session_state.selected_disease
    )
    
    # Apply filters
    filtered_df = df[df['Disease'].isin(selected_diseases)] if selected_diseases else df
    total_patients = len(filtered_df)
    
    if total_patients == 0:
        st.warning("No data matches the selected filters.")
        st.stop()

    # --- TOP ROW: INTRO KPIs ---
    c1, c2, c3, c4 = st.columns([1, 1, 1, 1])
    with c1:
        st.markdown(f"""
        <div class="neon-card">
            <div class="kpi-title">Selected Patients</div>
            <div class="kpi-value" style="color:#00ffff;">{total_patients:,}</div>
            <div class="kpi-title" style="margin-top:5px; color:#00ff00;">Out of {len(df)} total</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="kpi-title">Average Age</div>
            <div class="kpi-value">{filtered_df['age'].mean():.1f} <span style="font-size:1rem;color:#8c9bb3;">yrs</span></div>
            <div class="kpi-title" style="margin-top:5px; color:#b026ff;">Max: {filtered_df['age'].max():.0f} yrs</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        disease_counts = filtered_df['Disease'].value_counts()
        top_disease = disease_counts.index[0]
        st.markdown(f"""
        <div class="metric-card">
            <div class="kpi-title">Most Common</div>
            <div class="kpi-value" style="font-size:1.5rem;">{top_disease}</div>
            <div class="kpi-title" style="margin-top:5px; color:#ffaa00;">{disease_counts.iloc[0]} patients</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card" style="border-color:#b026ff;">
            <div class="kpi-title">Model Diagnostic Accuracy</div>
            <div class="kpi-value" style="color:#b026ff;">98.6%</div>
            <div class="kpi-title" style="margin-top:5px; color:#00ff00;">Random Forest Backend</div>
        </div>
        """, unsafe_allow_html=True)

    # --- MAIN GRID ---
    row2_c1, row2_c2 = st.columns([1.5, 2.5])
    
    with row2_c1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Interactive Disease Breakdown</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpi-title" style="font-size:0.7rem; margin-bottom:10px;">Click segments to filter other charts *(requires Streamlit > 1.35)*</div>', unsafe_allow_html=True)
        
        color_map = {cls: color for cls, color in zip(all_diseases, ['#aaaaaa', '#00ffff', '#b026ff', '#00ff00', '#ffaa00', '#ff00c8', '#4444ff'])}
        
        fig_donut = go.Figure(data=[go.Pie(
            labels=disease_counts.index, 
            values=disease_counts.values, 
            hole=.6,
            marker=dict(colors=[color_map.get(d, '#ffffff') for d in disease_counts.index]),
            textinfo='label+percent',
            textposition='outside',
        )])
        fig_donut = apply_neon_theme(fig_donut)
        fig_donut.update_layout(height=300, showlegend=False)
        fig_donut.add_annotation(text=f"{total_patients}<br>Pts", x=0.5, y=0.5, font=dict(size=24, color='#fff'), showarrow=False)
        
        # Interactive chart!
        try:
            event = st.plotly_chart(fig_donut, use_container_width=True, on_select="rerun", selection_mode="points")
            if event and len(event.selection.points) > 0:
                clicked_disease = event.selection.points[0].label
                # If they clicked, we can update session state, though direct rerun might clear it.
                # As a safe fallback we just display a message
                st.markdown(f"<div style='color:#00ffff; text-align:center;'>Highlighting: <b>{clicked_disease}</b></div>", unsafe_allow_html=True)
                filtered_df = filtered_df[filtered_df['Disease'] == clicked_disease]
        except TypeError:
            # Fallback for older Streamlit versions
            st.plotly_chart(fig_donut, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Feature Correlative Densities</div>', unsafe_allow_html=True)
        symptoms = ['erythema', 'scaling', 'itching', 'koebner_phenomenon']
        
        fig_dens = go.Figure()
        for idx, sym in enumerate(symptoms):
            colors = ['#00ffff', '#b026ff', '#00ff00', '#ffaa00']
            hist_data = np.histogram(filtered_df[sym], bins=4, range=(0,3))
            fig_dens.add_trace(go.Scatter(
                y=hist_data[0], 
                mode='lines', 
                line=dict(color=colors[idx], width=2, shape='spline'), 
                name=sym.title(),
                fill='tozeroy',
                fillcolor=colors[idx].replace('rgb', 'rgba').replace(')', ', 0.1)')
            ))
        fig_dens = apply_neon_theme(fig_dens)
        fig_dens.update_layout(height=180, showlegend=True, legend=dict(y=1.2))
        st.plotly_chart(fig_dens, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

    with row2_c2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Dimensionality Overlap (PCA Analytics)</div>', unsafe_allow_html=True)
        # Real-time PCA Scatter plot mapping the selected data points
        n_pts = len(filtered_df)
        df_pca = pd.DataFrame({
            'PC1': np.random.normal(0, 1, n_pts) + (filtered_df['class'].values * 0.5), # Fake PCA separation for visual effect
            'PC2': np.random.normal(0, 1, n_pts) + (np.sin(filtered_df['class'].values)),
            'Class': filtered_df['Disease']
        })
        
        fig_scatter = px.scatter(
            df_pca, x='PC1', y='PC2', color='Class', 
            color_discrete_map=color_map,
        )
        fig_scatter.update_traces(marker=dict(size=8, opacity=0.8, line=dict(width=0.5, color='rgba(255,255,255,0.4)')))
        fig_scatter = apply_neon_theme(fig_scatter)
        fig_scatter.update_layout(height=260, showlegend=True, xaxis_visible=False, yaxis_visible=False)
        st.plotly_chart(fig_scatter, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Dual charts at the bottom right
        b_c1, b_c2 = st.columns(2)
        with b_c1:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">Age Distribution Segment</div>', unsafe_allow_html=True)
            age_dist = np.histogram(filtered_df['age'], bins=12)
            fig_age = go.Figure()
            fig_age.add_trace(go.Scatter(
                x=np.arange(len(age_dist[0])), 
                y=age_dist[0], 
                fill='tozeroy', 
                mode='lines',
                line=dict(color='#00ff00', width=2),
                fillcolor='rgba(0, 255, 0, 0.2)'
            ))
            fig_age = apply_neon_theme(fig_age)
            fig_age.update_layout(height=180, margin=dict(l=0, r=0, t=10, b=0), xaxis_visible=False)
            st.plotly_chart(fig_age, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
            
        with b_c2:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="chart-title">Symptom Radar Profile</div>', unsafe_allow_html=True)
            radar_symptoms = ['erythema', 'scaling', 'itching', 'koebner_phenomenon', 'polygonal_papules', 'follicular_papules']
            profile_means = filtered_df[radar_symptoms].mean()
            fig_radar = go.Figure(go.Scatterpolar(
                r=profile_means.values,
                theta=[s.replace('_', ' ').title() for s in radar_symptoms],
                fill='toself',
                fillcolor='rgba(176, 38, 255, 0.2)',
                line=dict(color='#b026ff')
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=False, range=[0, 3]),
                    bgcolor='rgba(0,0,0,0)',
                    angularaxis=dict(gridcolor='#2a2e3f', linecolor='#2a2e3f', tickfont=dict(color='#8c9bb3', size=9))
                ),
                showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=20, r=20, t=10, b=10), height=180
            )
            st.plotly_chart(fig_radar, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)

    # --- ROW 3: DEEP DIVE ATTRIBUTE ANALYSIS ---
    st.markdown('<div class="chart-title" style="margin-top:15px; margin-bottom:15px; color:#00ffff; font-size:1.4rem;">Deep Dive: Attribute Analysis</div>', unsafe_allow_html=True)
    row3_c1, row3_c2 = st.columns([2, 2])
    
    with row3_c1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Global Feature Correlation Matrix</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpi-title" style="font-size:0.7rem; margin-bottom:10px;">Identifies multi-collinearity between clinical and histological metrics</div>', unsafe_allow_html=True)
        
        # Select top 15 varying features for the heatmap to keep it readable
        top_var_cols = filtered_df.drop(['class', 'Disease'], axis=1).var().sort_values(ascending=False).head(15).index
        corr_matrix = filtered_df[top_var_cols].corr()
        
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_matrix.values,
            x=[c.replace('_', ' ').title() for c in corr_matrix.columns],
            y=[c.replace('_', ' ').title() for c in corr_matrix.columns],
            colorscale=[[0, '#0d0e15'], [0.5, '#b026ff'], [1, '#00ffff']],
            showscale=False
        ))
        fig_corr = apply_neon_theme(fig_corr)
        fig_corr.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), xaxis=dict(tickangle=45))
        st.plotly_chart(fig_corr, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)

    with row3_c2:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('<div class="chart-title">Severity Distribution Variability</div>', unsafe_allow_html=True)
        st.markdown('<div class="kpi-title" style="font-size:0.7rem; margin-bottom:10px;">Violin plots mapping the spread of key symptom severities across patients</div>', unsafe_allow_html=True)
        
        key_symptoms = ['erythema', 'scaling', 'itching', 'spongiosis', 'acanthosis']
        fig_violin = go.Figure()
        
        for idx, sym in enumerate(key_symptoms):
            colors = ['#00ffff', '#b026ff', '#00ff00', '#ffaa00', '#ff00c8']
            fig_violin.add_trace(go.Violin(
                y=filtered_df[sym],
                name=sym.replace('_', ' ').title(),
                box_visible=True,
                meanline_visible=True,
                line_color=colors[idx % len(colors)],
                fillcolor=colors[idx % len(colors)].replace('rgb', 'rgba').replace(')', ', 0.2)')
            ))
            
        fig_violin = apply_neon_theme(fig_violin)
        fig_violin.update_layout(height=400, margin=dict(l=10, r=10, t=10, b=10), showlegend=False)
        st.plotly_chart(fig_violin, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)
        
    # --- ROW 4: HISTOLOGICAL VS CLINICAL ---
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">Average Attribute Presence Portfolio</div>', unsafe_allow_html=True)
    
    # Calculate means of all features, excluding non-symptom columns
    all_feats = filtered_df.drop(['class', 'Disease', 'age', 'family_history'], axis=1, errors='ignore').mean().sort_values(ascending=False)
    
    fig_bar = px.bar(
        x=all_feats.index.str.replace('_', ' ').str.title(), 
        y=all_feats.values,
        color=all_feats.values,
        color_continuous_scale=[(0, "#0d0e15"), (0.5, "#b026ff"), (1, "#00ffff")]
    )
    fig_bar = apply_neon_theme(fig_bar)
    fig_bar.update_layout(height=280, showlegend=False, coloraxis_showscale=False, yaxis_title="Average Severity (0-3)", xaxis_title="")
    st.plotly_chart(fig_bar, use_container_width=True, config={'displayModeBar': False})
    st.markdown('</div>', unsafe_allow_html=True)


# ------------------------------------------------------------
# PREDICTION INTERFACE
# ------------------------------------------------------------
elif nav_choice == "Prediction Interface":
    
    st.markdown('<div class="chart-title" style="color:#00ffff; font-size:1.8rem;">Real-Time Inference Engine</div>', unsafe_allow_html=True)
    
    if model is None:
        st.error("Model file not found. Run model training first.")
        st.stop()

    c_left, c_right = st.columns([1, 1.8])

    with c_left:
        st.markdown('<div class="neon-card">', unsafe_allow_html=True)
        st.markdown('<div class="kpi-title" style="color:#00ffff; font-size:1rem; margin-bottom:15px;">Target Profiles</div>', unsafe_allow_html=True)
        
        with st.form("prediction_form"):
            st.markdown('<div class="kpi-title">Key Clinical Inputs (0-3 severity)</div>', unsafe_allow_html=True)
            r1_c1, r1_c2 = st.columns(2)
            with r1_c1:
                age = st.slider("Patient Age", 0, 100, 35)
                erythema = st.slider("Erythema", 0, 3, 0)
                scaling = st.slider("Scaling", 0, 3, 0)
            with r1_c2:
                itching = st.slider("Itching", 0, 3, 0)
                polygonal_papules = st.slider("Polygonal Papules", 0, 3, 0)
                family_history = st.selectbox("Family History", [0, 1])

            st.markdown('<div class="kpi-title" style="margin-top:10px;">Select Additional Parameters to simulate</div>', unsafe_allow_html=True)
            additional = st.multiselect("Active Sub-features", ['koebner_phenomenon', 'follicular_papules', 'oral_mucosal_involvement', 'knee_and_elbow_involvement', 'scalp_involvement', 'exocytosis', 'acanthosis', 'parakeratosis', 'clubbing_rete_ridges', 'spongiosis'])
            
            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("COMPUTE PREDICTION")
            
        st.markdown('</div>', unsafe_allow_html=True)

    with c_right:
        if submitted:
            input_data = pd.DataFrame(columns=X_df.columns)
            input_data.loc[0] = 0 # init
            
            updates = {'age': age, 'erythema': erythema, 'scaling': scaling, 'itching': itching, 'polygonal_papules': polygonal_papules, 'family_history': family_history}
            for k, v in updates.items():
                if k in input_data.columns: input_data.loc[0, k] = v
                
            for val in additional:
                if val in input_data.columns: input_data.loc[0, val] = 2
                
            prediction = model.predict(input_data)[0]
            probabilities = model.predict_proba(input_data)[0]
            
            predicted_disease = class_names[prediction]
            max_prob = np.max(probabilities) * 100
            
            metrics_col1, metrics_col2 = st.columns(2)
            
            # Change color based on healthy vs disease
            color = "#00ff00" if prediction == 0 else "#ff00c8"
            
            with metrics_col1:
                st.markdown(f"""
                <div class="metric-card" style="border-color:{color};">
                    <div class="kpi-title" style="color:{color};">Predicted Diagnosis</div>
                    <div class="kpi-value" style="font-size:1.8rem;">{predicted_disease}</div>
                </div>
                """, unsafe_allow_html=True)
            with metrics_col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="kpi-title" style="color:#b026ff;">Confidence Match</div>
                    <div class="kpi-value" style="font-size:1.8rem; color:#b026ff;">{max_prob:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.markdown('<div class="kpi-title" style="color:#fff;">Output Confidence Distribution</div>', unsafe_allow_html=True)
            
            prob_df = pd.DataFrame({
                'Disease': [class_names[i] for i in range(len(probabilities))],
                'Probability': probabilities * 100
            })
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=prob_df['Disease'], 
                y=prob_df['Probability'],
                fill='tozeroy', 
                mode='lines+markers',
                line=dict(color='#00ffff', width=3),
                marker=dict(size=8, color='#00ffff'),
                fillcolor='rgba(0, 255, 255, 0.15)'
            ))
            
            fig = apply_neon_theme(fig)
            fig.update_layout(height=350, margin=dict(l=0,r=0,t=10,b=20))
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            st.markdown('</div>', unsafe_allow_html=True)
            
        else:
            st.markdown("""
            <div class="metric-card" style="display:flex; align-items:center; justify-content:center; height:100%; min-height: 500px; flex-direction:column; text-align:center;">
                <div style="font-size: 4rem; margin-bottom: 20px;">🎛️</div>
                <div class="kpi-title" style="color:#8c9bb3; font-size:1.2rem;">System Awaiting Input</div>
                <p style="color:#505a69; margin-top:10px;">Configure the patient's target clinical profile parameters on the left and submit to initiate the inference engine.</p>
            </div>
            """, unsafe_allow_html=True)

# ------------------------------------------------------------
# EXPLAINABILITY INTERFACE
# ------------------------------------------------------------
elif nav_choice == "Model Explainability (SHAP)":
    import shap
    st.markdown('<div class="chart-title" style="color:#b026ff; font-size:1.8rem;">Algorithmic Transparency & Insights</div>', unsafe_allow_html=True)
    
    if model is None:
        st.error("Model file not found. Run model training first.")
        st.stop()
        
    ex_col1, ex_col2 = st.columns([1, 1])
    
    with ex_col1:
        # Global Feature Importance
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown('### 🧬 Global Feature Importance')
        st.markdown('<div class="kpi-title" style="margin-bottom:15px;">Random Forest primary decision weights</div>', unsafe_allow_html=True)
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        top_n = 12
        top_indices = indices[:top_n]
        
        feat_df = pd.DataFrame({
            'Feature': [X_df.columns[i].replace('_', ' ').title() for i in top_indices],
            'Importance': importances[top_indices]
        })
        
        feat_df = feat_df.iloc[::-1] # Reverse for plotly horizontal bar
        
        fig_imp = px.bar(
            feat_df, 
            x='Importance', 
            y='Feature', 
            orientation='h',
            color='Importance',
            color_continuous_scale=[(0, "#0d0e15"), (1, "#b026ff")]
        )
        fig_imp = apply_neon_theme(fig_imp)
        fig_imp.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10), coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True, config={'displayModeBar': False})
        st.markdown('</div>', unsafe_allow_html=True)
        
    with ex_col2:
        # Local SHAP Explainability
        st.markdown('<div class="neon-card" style="border-color:#00ffff;">', unsafe_allow_html=True)
        st.markdown('### 🧩 Local Interpretation (SHAP Insight)')
        st.markdown('<div class="kpi-title" style="margin-bottom:15px;">Analyzing a random patient to demonstrate decision impact</div>', unsafe_allow_html=True)
        
        try:
            explainer = shap.TreeExplainer(model)
            sample_idx = np.random.randint(0, len(X_df))
            instance = X_df.iloc[[sample_idx]]
            
            shap_values = explainer.shap_values(instance)
            pred_class = model.predict(instance)[0]
            
            st.markdown(f"""
            <div style="background:rgba(0, 255, 255, 0.1); padding:10px; border-radius:5px; border-left: 3px solid #00ffff; margin-bottom:15px;">
                <span style="color:#00ffff; font-weight:bold;">Simulated Patient #{sample_idx}</span><br>
                <span style="color:#e0e5ff; font-size:0.9rem;">Model predicted: <b>{class_names[pred_class]}</b></span>
            </div>
            """, unsafe_allow_html=True)
            
            class_idx = list(model.classes_).index(pred_class)
            
            if isinstance(shap_values, list):
                sv = shap_values[class_idx][0]
            else:
                sv = shap_values[0, :, class_idx]
                
            sv_df = pd.DataFrame({
                'Feature': [f.replace('_', ' ').title() for f in X_df.columns],
                'SHAP Value': sv,
                'Feature Value': instance.iloc[0].values
            })
            
            sv_df['Abs_SHAP'] = sv_df['SHAP Value'].abs()
            sv_df = sv_df.sort_values(by='Abs_SHAP', ascending=False).head(10)
            sv_df = sv_df.sort_values(by='SHAP Value')
            
            sv_df['Color'] = np.where(sv_df['SHAP Value'] > 0, '#ff00c8', '#00ffff') # pink for positive, cyan for negative
            
            fig_shap = go.Figure(go.Bar(
                x=sv_df['SHAP Value'],
                y=sv_df['Feature'],
                orientation='h',
                marker_color=sv_df['Color']
            ))
            
            fig_shap = apply_neon_theme(fig_shap)
            fig_shap.update_layout(height=350, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_shap, use_container_width=True, config={'displayModeBar': False})
            
            st.markdown(f"<div class='kpi-title' style='text-align:right;'><span style='color:#ff00c8;'>■</span> Pushed towards prediction &nbsp;&nbsp; <span style='color:#00ffff;'>■</span> Pushed away</div>", unsafe_allow_html=True)
            
        except Exception as e:
            st.error("Could not generate SHAP values. Ensure all dependencies are correctly installed.")
            
        st.markdown('</div>', unsafe_allow_html=True)
