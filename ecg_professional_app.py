import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# Try to import plotly, fall back to matplotlib if not available
try:
    import plotly.graph_objects as go
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    try:
        import matplotlib.pyplot as plt
        PLOTLY_AVAILABLE = False
        st.warning("Plotly not available. Using Matplotlib for visualizations.")
    except ImportError:
        PLOTLY_AVAILABLE = False
        st.error("No visualization library available. Please install plotly or matplotlib.")

# Set page config
st.set_page_config(
    page_title="ECG Abnormality Classifier",
    page_icon="♥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Professional CSS for pitch black theme with magenta/cyan accents
def load_css():
    st.markdown("""
    <style>
    /* Hide sidebar completely */
    .css-1d391kg, .css-1cypcdb, .css-17eq0hr, section[data-testid="stSidebar"] {
        display: none !important;
    }

    /* Main background - Pure pitch black */
    .main .block-container, .stApp, [data-testid="stAppViewContainer"] {
        background-color: #000000 !important;
        color: #FFFFFF !important;
        padding-top: 1rem;
        max-width: 100% !important;
    }

    /* Headers - Professional styling */
    h1, h2, h3, h4, h5, h6 {
        color: #FFFFFF !important;
        font-family: 'Segoe UI', 'Arial', sans-serif !important;
        font-weight: 600 !important;
        margin-bottom: 1rem !important;
    }

    h1 {
        color: #FF00FF !important; /* Magenta for main titles */
        text-align: center;
        font-size: 2.5rem !important;
        margin: 2rem 0 !important;
    }

    h2 {
        color: #00FFFF !important; /* Cyan for section headers */
        font-size: 1.8rem !important;
        border-bottom: 2px solid #00FFFF;
        padding-bottom: 0.5rem;
    }

    h3 {
        color: #FF00FF !important; /* Magenta for subsections */
        font-size: 1.4rem !important;
    }

    /* Professional metric containers */
    .metric-container {
        background: linear-gradient(135deg, #111111 0%, #222222 100%);
        border: 1px solid #FF00FF;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 12px rgba(255, 0, 255, 0.15);
        transition: all 0.3s ease;
    }

    .metric-container:hover {
        border-color: #00FFFF;
        box-shadow: 0 6px 20px rgba(0, 255, 255, 0.2);
    }

    /* Status boxes */
    .success-box {
        background: linear-gradient(135deg, #001a1a 0%, #003333 100%);
        border: 2px solid #00FFFF;
        color: #00FFFF;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        font-weight: 500;
    }

    .error-box {
        background: linear-gradient(135deg, #1a001a 0%, #330033 100%);
        border: 2px solid #FF00FF;
        color: #FF00FF;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        font-weight: 500;
    }

    .warning-box {
        background: linear-gradient(135deg, #1a1a00 0%, #333300 100%);
        border: 2px solid #FFFF00;
        color: #FFFF00;
        padding: 1.5rem;
        border-radius: 8px;
        margin: 1rem 0;
        font-weight: 500;
    }

    /* Professional buttons */
    .stButton > button {
        background: linear-gradient(135deg, #FF00FF 0%, #8000FF 100%);
        color: #FFFFFF;
        border: none;
        border-radius: 6px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .stButton > button:hover {
        background: linear-gradient(135deg, #00FFFF 0%, #0080FF 100%);
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 255, 255, 0.3);
    }

    /* Radio buttons and selections */
    .stRadio > div {
        background-color: #111111;
        border-radius: 8px;
        padding: 1rem;
        border: 1px solid #333333;
    }

    .stRadio label {
        color: #FFFFFF !important;
        font-weight: 500;
    }

    /* File uploader */
    .stFileUploader > div {
        background-color: #111111;
        border: 2px dashed #FF00FF;
        border-radius: 8px;
        padding: 2rem;
        text-align: center;
    }

    .stFileUploader > div:hover {
        border-color: #00FFFF;
        background-color: #1a1a1a;
    }

    /* Selectbox and slider styling */
    .stSelectbox > div > div, .stSlider > div {
        background-color: #111111 !important;
        border: 1px solid #333333 !important;
        border-radius: 6px !important;
    }

    /* Progress and spinner */
    .stProgress .stProgress-bar {
        background: linear-gradient(90deg, #FF00FF 0%, #00FFFF 100%);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        background-color: #111111;
        border-radius: 8px;
        border: 1px solid #333333;
    }

    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: #FFFFFF;
        border-radius: 6px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #FF00FF 0%, #8000FF 100%);
        color: #FFFFFF;
    }

    /* Data tables */
    .dataframe {
        background-color: #111111 !important;
        color: #FFFFFF !important;
        border: 1px solid #333333 !important;
    }

    .dataframe th {
        background-color: #222222 !important;
        color: #FF00FF !important;
        font-weight: 600 !important;
    }

    .dataframe td {
        background-color: #111111 !important;
        color: #FFFFFF !important;
    }

    /* Charts and metrics */
    .metric-value {
        color: #00FFFF !important;
        font-size: 2rem !important;
        font-weight: 700 !important;
    }

    .metric-label {
        color: #FFFFFF !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Remove Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Custom scrollbar */
    ::-webkit-scrollbar {
        width: 8px;
        background-color: #000000;
    }

    ::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #FF00FF 0%, #00FFFF 100%);
        border-radius: 4px;
    }

    /* Text styling */
    p, div, span {
        color: #FFFFFF !important;
    }

    /* Professional spacing */
    .stMarkdown {
        margin-bottom: 1rem;
    }

    /* Navigation styling */
    .nav-container {
        background: linear-gradient(135deg, #111111 0%, #222222 100%);
        border: 1px solid #333333;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 2rem;
    }

    .nav-button {
        background: linear-gradient(135deg, #333333 0%, #444444 100%);
        border: 1px solid #FF00FF;
        color: #FFFFFF;
        padding: 0.5rem 1rem;
        margin: 0.25rem;
        border-radius: 6px;
        cursor: pointer;
        transition: all 0.3s ease;
        display: inline-block;
        text-decoration: none;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    .nav-button:hover {
        background: linear-gradient(135deg, #FF00FF 0%, #8000FF 100%);
        border-color: #00FFFF;
    }

    .nav-button.active {
        background: linear-gradient(135deg, #00FFFF 0%, #0080FF 100%);
        border-color: #00FFFF;
    }

    </style>
    """, unsafe_allow_html=True)

class ECGClassifierApp:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        """Load the trained ECG model"""
        model_path = "ecg_abnormality_model.joblib"
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
                return True
            except Exception as e:
                st.error(f"Error loading model: {str(e)}")
                return False
        return False

    def predict_ecg(self, ecg_data):
        """Make prediction on ECG data"""
        if self.model is None:
            return None, None

        try:
            if len(ecg_data.shape) == 1:
                ecg_data = ecg_data.reshape(1, -1)

            prediction = self.model.predict(ecg_data)[0]
            probability = self.model.predict_proba(ecg_data)[0]

            return prediction, probability
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            return None, None

    def plot_ecg_signal(self, ecg_data, title="ECG Signal Analysis"):
        """Create an ECG plot using available visualization library"""
        # Ensure ecg_data is a numpy array and has proper shape
        if isinstance(ecg_data, list):
            ecg_data = np.array(ecg_data)

        # Debug information
        print(f"ECG Data shape: {ecg_data.shape}")
        print(f"ECG Data range: {np.min(ecg_data):.3f} to {np.max(ecg_data):.3f}")
        print(f"ECG Data first 5 values: {ecg_data[:5]}")

        # Try Plotly first
        try:
            if PLOTLY_AVAILABLE:
                # Create x-axis values (sample indices)
                x_values = list(range(len(ecg_data)))

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=x_values,
                    y=ecg_data.tolist(),  # Convert to list for Plotly
                    mode='lines',
                    name='ECG Signal',
                    line=dict(color='#00FFFF', width=2),
                    hovertemplate='Sample: %{x}<br>Amplitude: %{y:.3f}<extra></extra>'
                ))

                fig.update_layout(
                    title=dict(
                        text=title,
                        font=dict(color='#FF00FF', size=18),
                        x=0.5
                    ),
                    xaxis=dict(
                        title='Sample Points',
                        color='#FFFFFF',
                        gridcolor='#333333',
                        title_font=dict(color='#00FFFF'),
                        showgrid=True,
                        range=[0, len(ecg_data)]
                    ),
                    yaxis=dict(
                        title='Amplitude',
                        color='#FFFFFF',
                        gridcolor='#333333',
                        title_font=dict(color='#00FFFF'),
                        showgrid=True,
                        range=[np.min(ecg_data) * 1.1, np.max(ecg_data) * 1.1]
                    ),
                    plot_bgcolor='#000000',
                    paper_bgcolor='#000000',
                    font=dict(color='#FFFFFF'),
                    height=500,
                    showlegend=True,
                    legend=dict(
                        font=dict(color='#FFFFFF'),
                        bgcolor='rgba(0,0,0,0.5)'
                    )
                )

                print("Plotly figure created successfully")
                return fig, 'plotly'

        except Exception as e:
            print(f"Error creating Plotly figure: {e}")

        # Try Matplotlib as fallback
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(12, 6))
            x_values = range(len(ecg_data))
            ax.plot(x_values, ecg_data, color='#00FFFF', linewidth=2)
            ax.set_title(title, color='#FF00FF', fontsize=18, fontweight='bold')
            ax.set_xlabel('Sample Points', color='#00FFFF', fontweight='bold')
            ax.set_ylabel('Amplitude', color='#00FFFF', fontweight='bold')
            ax.set_facecolor('#000000')
            fig.patch.set_facecolor('#000000')
            ax.tick_params(colors='#FFFFFF')
            ax.grid(True, color='#333333', alpha=0.3)

            print("Matplotlib figure created successfully")
            return fig, 'matplotlib'

        except Exception as e:
            print(f"Error creating Matplotlib figure: {e}")
            return None, 'none'

def main():
    load_css()

    # Initialize the app
    app = ECGClassifierApp()

    # Professional header
    st.markdown("""
    <h1>ECG ABNORMALITY CLASSIFIER</h1>
    <div style='text-align: center; margin-bottom: 3rem;'>
        <p style='font-size: 1.2rem; color: #CCCCCC; font-weight: 500; letter-spacing: 1px;'>
            ADVANCED CARDIAC RHYTHM ANALYSIS SYSTEM
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Navigation
    page_options = ["ECG ANALYSIS", "DOCUMENTATION", "PERFORMANCE METRICS"]

    st.markdown('<div class="nav-container">', unsafe_allow_html=True)
    cols = st.columns(len(page_options))

    if 'current_page' not in st.session_state:
        st.session_state.current_page = "ECG ANALYSIS"

    for i, option in enumerate(page_options):
        with cols[i]:
            if st.button(option, key=f"nav_{i}"):
                st.session_state.current_page = option

    st.markdown('</div>', unsafe_allow_html=True)

    # Display current page
    if st.session_state.current_page == "ECG ANALYSIS":
        show_analysis_page(app)
    elif st.session_state.current_page == "DOCUMENTATION":
        show_documentation_page()
    elif st.session_state.current_page == "PERFORMANCE METRICS":
        show_performance_page()

def show_analysis_page(app):
    """ECG Analysis page"""

    # Model status check
    if app.model is None:
        st.markdown("""
        <div class="error-box">
            <h3>MODEL NOT AVAILABLE</h3>
            <p>Please ensure the model file 'ecg_abnormality_model.joblib' is in the current directory.</p>
            <p>Run the training script first: <code>python ecg_abnormality_classifier.py</code></p>
        </div>
        """, unsafe_allow_html=True)
        return
    else:
        st.markdown("""
        <div class="success-box">
            <h3>MODEL STATUS: ACTIVE</h3>
            <p>ECG Classification Model Successfully Loaded</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("## DATA INPUT SELECTION")

    # Analysis options
    analysis_method = st.radio(
        "SELECT ANALYSIS METHOD:",
        ["Upload ECG Data", "Load Sample Data", "Generate Demo Data"],
        horizontal=True
    )

    ecg_data = None

    if analysis_method == "Upload ECG Data":
        st.markdown("### FILE UPLOAD")
        uploaded_file = st.file_uploader(
            "Upload CSV file with ECG signal data (187 features per sample)",
            type=['csv']
        )

        if uploaded_file is not None:
            try:
                data = pd.read_csv(uploaded_file, header=None)
                if data.shape[1] >= 187:
                    ecg_data = data.iloc[0, :187].values
                    st.markdown(f"""
                    <div class="success-box">
                        FILE UPLOADED SUCCESSFULLY<br>
                        Data Shape: {data.shape}
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="error-box">
                        INVALID FILE FORMAT<br>
                        Expected 187+ columns, received {data.shape[1]}
                    </div>
                    """, unsafe_allow_html=True)
            except Exception as e:
                st.markdown(f"""
                <div class="error-box">
                    FILE READ ERROR<br>
                    {str(e)}
                </div>
                """, unsafe_allow_html=True)

    elif analysis_method == "Load Sample Data":
        st.markdown("### SAMPLE DATA SELECTION")

        possible_paths = [
            r"C:\Users\KritishJaitely\.cache\kagglehub\datasets\shayanfazeli\heartbeat\versions\1\mitbih_test.csv",
            "/mnt/c/Users/KritishJaitely/.cache/kagglehub/datasets/shayanfazeli/heartbeat/versions/1/mitbih_test.csv"
        ]

        test_data = None
        for path in possible_paths:
            if os.path.exists(path):
                try:
                    test_data = pd.read_csv(path, header=None)
                    break
                except:
                    continue

        if test_data is not None:
            sample_idx = st.slider("SAMPLE INDEX", 0, min(len(test_data)-1, 1000), 0)
            ecg_data = test_data.iloc[sample_idx, :-1].values
            actual_class = int(test_data.iloc[sample_idx, -1])

            st.markdown(f"""
            <div class="metric-container">
                <strong>SELECTED SAMPLE:</strong> #{sample_idx}<br>
                <strong>ORIGINAL CLASS:</strong> {actual_class}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="warning-box">
                TEST DATASET NOT FOUND<br>
                Please use alternative analysis methods
            </div>
            """, unsafe_allow_html=True)

    elif analysis_method == "Generate Demo Data":
        st.markdown("### SYNTHETIC DATA GENERATION")

        signal_type = st.selectbox(
            "SIGNAL TYPE:",
            ["Normal Rhythm", "Irregular Pattern", "Random Signal"]
        )

        if st.button("GENERATE SIGNAL"):
            if signal_type == "Normal Rhythm":
                t = np.linspace(0, 4*np.pi, 187)
                ecg_data = np.sin(t) + 0.3*np.sin(3*t) + 0.1*np.random.normal(0, 1, 187)
            elif signal_type == "Irregular Pattern":
                t = np.linspace(0, 4*np.pi, 187)
                ecg_data = np.sin(t) + 0.8*np.sin(7*t) + 0.5*np.random.normal(0, 1, 187)
            else:
                ecg_data = np.random.normal(0, 1, 187)

            # Store generated data in session state
            st.session_state['generated_ecg_data'] = ecg_data
            st.session_state['signal_type'] = signal_type

            st.markdown("""
            <div class="success-box">
                SYNTHETIC ECG SIGNAL GENERATED SUCCESSFULLY
            </div>
            """, unsafe_allow_html=True)

        # Use generated data if available
        if 'generated_ecg_data' in st.session_state:
            ecg_data = st.session_state['generated_ecg_data']

    # Analysis section
    if ecg_data is not None:
        st.markdown("## SIGNAL ANALYSIS")

        col1, col2 = st.columns([3, 1])

        with col1:
            # Plot ECG signal
            try:
                result = app.plot_ecg_signal(ecg_data, "ECG SIGNAL VISUALIZATION")

                if result and len(result) == 2:
                    fig, chart_type = result

                    if fig is not None:
                        # Display the appropriate chart type
                        if chart_type == 'plotly':
                            st.plotly_chart(fig, use_container_width=True)
                        elif chart_type == 'matplotlib':
                            st.pyplot(fig)

                        # Show signal info
                        st.markdown(f"""
                        <div style="background: #1a1a1a; padding: 1rem; border-radius: 5px; margin-top: 1rem;">
                            <small style="color: #CCCCCC;">
                                ECG Signal: {len(ecg_data)} samples |
                                Range: {np.min(ecg_data):.3f} to {np.max(ecg_data):.3f} |
                                Chart: {chart_type.title()}
                            </small>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        # All chart methods failed, show Streamlit fallback
                        st.markdown("""
                        <div style="background: #1a1a1a; padding: 1rem; border-radius: 5px; border-left: 3px solid #FF00FF;">
                            <strong style="color: #FF00FF;">Using Streamlit Native Chart</strong><br>
                            <small style="color: #CCCCCC;">Primary chart libraries unavailable</small>
                        </div>
                        """, unsafe_allow_html=True)

                        # Streamlit fallback chart
                        chart_data = pd.DataFrame({
                            'Amplitude': ecg_data
                        })
                        st.line_chart(chart_data)

                        st.markdown(f"""
                        <div style="background: #1a1a1a; padding: 1rem; border-radius: 5px; margin-top: 1rem;">
                            <small style="color: #CCCCCC;">
                                ECG Signal: {len(ecg_data)} samples |
                                Range: {np.min(ecg_data):.3f} to {np.max(ecg_data):.3f}
                            </small>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    # Fallback if function returns unexpected format
                    st.markdown("""
                    <div style="background: #1a1a1a; padding: 1rem; border-radius: 5px; border-left: 3px solid #00FFFF;">
                        <strong style="color: #00FFFF;">Streamlit Chart Fallback</strong><br>
                        <small style="color: #CCCCCC;">Using built-in visualization</small>
                    </div>
                    """, unsafe_allow_html=True)

                    chart_data = pd.DataFrame({
                        'Amplitude': ecg_data
                    })
                    st.line_chart(chart_data)

            except Exception as e:
                st.markdown(f"""
                <div class="error-box">
                    CHART ERROR: {str(e)}<br>
                    Switching to backup visualization
                </div>
                """, unsafe_allow_html=True)

                # Final fallback: Show a simple line chart using Streamlit
                try:
                    chart_data = pd.DataFrame({
                        'Amplitude': ecg_data
                    })
                    st.line_chart(chart_data)

                    st.markdown("""
                    <div class="success-box">
                        BACKUP CHART DISPLAYED SUCCESSFULLY
                    </div>
                    """, unsafe_allow_html=True)

                except Exception as fallback_error:
                    st.markdown(f"""
                    <div class="error-box">
                        ALL CHARTS FAILED<br>
                        {str(fallback_error)}
                    </div>
                    """, unsafe_allow_html=True)

        with col2:
            # Signal statistics
            st.markdown("### SIGNAL STATISTICS")

            stats = {
                "MEAN": f"{np.mean(ecg_data):.4f}",
                "STD DEV": f"{np.std(ecg_data):.4f}",
                "MINIMUM": f"{np.min(ecg_data):.4f}",
                "MAXIMUM": f"{np.max(ecg_data):.4f}",
                "RANGE": f"{np.ptp(ecg_data):.4f}"
            }

            for stat, value in stats.items():
                st.markdown(f"""
                <div class="metric-container">
                    <div class="metric-label">{stat}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """, unsafe_allow_html=True)

        # Prediction section
        st.markdown("## AI CLASSIFICATION RESULTS")

        if st.button("ANALYZE ECG SIGNAL"):
            with st.spinner("PROCESSING ECG DATA..."):
                prediction, probability = app.predict_ecg(ecg_data)

                if prediction is not None:
                    col1, col2, col3 = st.columns([1, 2, 1])

                    with col2:
                        if prediction == 0:
                            st.markdown("""
                            <div class="success-box" style="text-align: center; font-size: 1.3rem;">
                                <h3>CLASSIFICATION: NORMAL</h3>
                                <p>No abnormal patterns detected in ECG signal</p>
                                <p><strong>RECOMMENDATION:</strong> Regular monitoring advised</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="error-box" style="text-align: center; font-size: 1.3rem;">
                                <h3>CLASSIFICATION: ABNORMAL</h3>
                                <p>Potential abnormality detected in ECG signal</p>
                                <p><strong>RECOMMENDATION:</strong> Consult healthcare professional</p>
                            </div>
                            """, unsafe_allow_html=True)

                    # Confidence metrics
                    st.markdown("### CONFIDENCE ANALYSIS")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.markdown(f"""
                        <div class="metric-container" style="text-align: center;">
                            <div class="metric-label">NORMAL PROBABILITY</div>
                            <div class="metric-value" style="color: #00FFFF;">
                                {probability[0]:.1%}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown(f"""
                        <div class="metric-container" style="text-align: center;">
                            <div class="metric-label">ABNORMAL PROBABILITY</div>
                            <div class="metric-value" style="color: #FF00FF;">
                                {probability[1]:.1%}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                    # Professional disclaimer
                    st.markdown("""
                    <div style="margin-top: 2rem; padding: 1.5rem; background: linear-gradient(135deg, #1a1a00 0%, #333300 100%); border: 1px solid #FFFF00; border-radius: 8px;">
                        <h4 style="color: #FFFF00; margin-bottom: 1rem;">MEDICAL DISCLAIMER</h4>
                        <p style="color: #FFFFFF; margin: 0;">This is an educational AI model for demonstration purposes only.
                        Not intended for actual medical diagnosis. Always consult qualified healthcare professionals
                        for medical advice and diagnosis.</p>
                    </div>
                    """, unsafe_allow_html=True)

def show_documentation_page():
    """Documentation page with better layout"""
    st.markdown("## SYSTEM DOCUMENTATION")

    # Navigation buttons for sections
    st.markdown('<div class="nav-container">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns(3)

    if 'doc_section' not in st.session_state:
        st.session_state.doc_section = "PROJECT OVERVIEW"

    with col1:
        if st.button("PROJECT OVERVIEW", key="doc_nav_1"):
            st.session_state.doc_section = "PROJECT OVERVIEW"
    with col2:
        if st.button("TECHNICAL SPECIFICATIONS", key="doc_nav_2"):
            st.session_state.doc_section = "TECHNICAL SPECIFICATIONS"
    with col3:
        if st.button("USAGE INSTRUCTIONS", key="doc_nav_3"):
            st.session_state.doc_section = "USAGE INSTRUCTIONS"

    st.markdown('</div>', unsafe_allow_html=True)

    # Display selected section with two-column layout
    if st.session_state.doc_section == "PROJECT OVERVIEW":
        show_project_overview()
    elif st.session_state.doc_section == "TECHNICAL SPECIFICATIONS":
        show_technical_specs()
    elif st.session_state.doc_section == "USAGE INSTRUCTIONS":
        show_usage_instructions()

def show_project_overview():
    """Project overview with two-column layout"""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; height: 100%;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">SYSTEM OVERVIEW</h3>
            <p style="color: #FFFFFF; line-height: 1.6; margin-bottom: 1rem;">
                This ECG Abnormality Classifier represents a professional-grade AI system designed for
                cardiac rhythm analysis. The application demonstrates advanced machine learning techniques
                applied to electrocardiogram signal processing.
            </p>
            <p style="color: #FFFFFF; line-height: 1.6;">
                Inspired by Sunfox Technologies' portable ECG devices, this system provides real-time
                analysis capabilities suitable for clinical and educational environments.
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
            <h3 style="color: #00FFFF; margin-bottom: 1.5rem;">KEY FEATURES</h3>
            <ul style="color: #FFFFFF; line-height: 1.8;">
                <li>Real-time ECG signal analysis</li>
                <li>Binary classification (Normal vs Abnormal)</li>
                <li>High accuracy performance (96.38%)</li>
                <li>Professional medical-grade interface</li>
                <li>Comprehensive statistical analysis</li>
                <li>Interactive signal visualization</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; height: 100%;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">APPLICATIONS</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">Portable ECG Devices</strong><br>
                    Integration with handheld ECG monitors for immediate analysis
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">Telemedicine Platforms</strong><br>
                    Remote cardiac assessment and monitoring
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">Clinical Decision Support</strong><br>
                    Assisting healthcare professionals in diagnosis
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">Medical Education</strong><br>
                    Training and demonstration purposes
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Performance metrics row
    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #FF00FF; text-align: center;">
            <div style="color: #FF00FF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">ACCURACY</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">96.38%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #00FFFF; text-align: center;">
            <div style="color: #00FFFF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">SAMPLES</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">109K+</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #FF00FF; text-align: center;">
            <div style="color: #FF00FF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">FEATURES</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">187</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #00FFFF; text-align: center;">
            <div style="color: #00FFFF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">RESPONSE</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">&lt; 1s</div>
        </div>
        """, unsafe_allow_html=True)

def show_technical_specs():
    """Technical specifications with two-column layout"""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; margin-bottom: 1rem;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">MACHINE LEARNING MODEL</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Algorithm:</span>
                    <span style="color: #00FFFF;">Random Forest Classifier</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Number of Trees:</span>
                    <span style="color: #00FFFF;">100</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Maximum Depth:</span>
                    <span style="color: #00FFFF;">10</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Min Samples Split:</span>
                    <span style="color: #00FFFF;">5</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Min Samples Leaf:</span>
                    <span style="color: #00FFFF;">2</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Random State:</span>
                    <span style="color: #00FFFF;">42</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">DATA SPECIFICATIONS</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Training Samples:</span>
                    <span style="color: #00FFFF;">87,554</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Test Samples:</span>
                    <span style="color: #00FFFF;">21,892</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Feature Count:</span>
                    <span style="color: #00FFFF;">187 ECG points</span>
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                    <span>Input Format:</span>
                    <span style="color: #00FFFF;">CSV Files</span>
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span>Classification:</span>
                    <span style="color: #00FFFF;">Binary (Normal/Abnormal)</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; margin-bottom: 1rem;">
            <h3 style="color: #00FFFF; margin-bottom: 1.5rem;">FRAMEWORK ARCHITECTURE</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #FF00FF;">
                    <strong style="color: #FF00FF;">Frontend Layer</strong><br>
                    <span style="font-size: 0.9rem;">Streamlit web interface with interactive visualizations</span>
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Processing Layer</strong><br>
                    <span style="font-size: 0.9rem;">Pandas & NumPy for data preprocessing and analysis</span>
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #FF00FF;">
                    <strong style="color: #FF00FF;">ML Layer</strong><br>
                    <span style="font-size: 0.9rem;">Scikit-learn RandomForest with optimized parameters</span>
                </div>
                <div style="padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Visualization Layer</strong><br>
                    <span style="font-size: 0.9rem;">Plotly for interactive ECG signal graphs</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
            <h3 style="color: #00FFFF; margin-bottom: 1.5rem;">MODEL FEATURES</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #FF00FF;">Real-time Processing</strong> - Instant predictions
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #FF00FF;">High Accuracy</strong> - 96.38% classification rate
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #FF00FF;">Robust Design</strong> - Handles various ECG patterns
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #FF00FF;">Scalable</strong> - Supports batch processing
                </div>
                <div style="padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #FF00FF;">Deployable</strong> - Production-ready model
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_usage_instructions():
    """Usage instructions with two-column layout"""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; margin-bottom: 1rem;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">INSTALLATION STEPS</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Step 1:</strong> Install Python 3.8 or higher
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Step 2:</strong> Install dependencies<br>
                    <code style="color: #FF00FF;">pip install -r requirements.txt</code>
                </div>
                <div style="margin-bottom: 1rem; padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Step 3:</strong> Ensure model file exists<br>
                    <code style="color: #FF00FF;">ecg_abnormality_model.joblib</code>
                </div>
                <div style="padding: 1rem; background: #1a1a1a; border-radius: 5px; border-left: 3px solid #00FFFF;">
                    <strong style="color: #00FFFF;">Step 4:</strong> Launch application<br>
                    <code style="color: #FF00FF;">streamlit run ecg_professional_app.py</code>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
            <h3 style="color: #FF00FF; margin-bottom: 1.5rem;">ANALYSIS PROCESS</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">1.</strong> Select data input method
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">2.</strong> Load or generate ECG signal
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">3.</strong> Review signal visualization
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">4.</strong> Execute AI classification
                </div>
                <div style="margin-bottom: 0.8rem; padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">5.</strong> Interpret results
                </div>
                <div style="padding: 0.8rem; background: #1a1a1a; border-radius: 5px;">
                    <strong style="color: #00FFFF;">6.</strong> Follow recommendations
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333; margin-bottom: 1rem;">
            <h3 style="color: #00FFFF; margin-bottom: 1.5rem;">DATA INPUT METHODS</h3>
            <div style="color: #FFFFFF; line-height: 1.8;">
                <div style="margin-bottom: 1.5rem; padding: 1.2rem; background: #1a1a1a; border-radius: 8px; border: 1px solid #FF00FF;">
                    <h4 style="color: #FF00FF; margin-bottom: 0.8rem;">Upload ECG Data</h4>
                    <ul style="margin: 0; padding-left: 1.2rem;">
                        <li>Prepare CSV file with ECG signals</li>
                        <li>Ensure 187+ columns per row</li>
                        <li>Upload via interface</li>
                        <li>System processes automatically</li>
                    </ul>
                </div>
                <div style="margin-bottom: 1.5rem; padding: 1.2rem; background: #1a1a1a; border-radius: 8px; border: 1px solid #00FFFF;">
                    <h4 style="color: #00FFFF; margin-bottom: 0.8rem;">Load Sample Data</h4>
                    <ul style="margin: 0; padding-left: 1.2rem;">
                        <li>Uses pre-processed dataset</li>
                        <li>Select sample via slider</li>
                        <li>View original classification</li>
                        <li>Immediate analysis ready</li>
                    </ul>
                </div>
                <div style="padding: 1.2rem; background: #1a1a1a; border-radius: 8px; border: 1px solid #FF00FF;">
                    <h4 style="color: #FF00FF; margin-bottom: 0.8rem;">Generate Demo Data</h4>
                    <ul style="margin: 0; padding-left: 1.2rem;">
                        <li>Creates synthetic ECG signals</li>
                        <li>Three patterns available</li>
                        <li>Perfect for demonstration</li>
                        <li>No external data needed</li>
                    </ul>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_performance_page():
    """Model performance visualization page"""
    st.markdown("## PERFORMANCE ANALYTICS")

    # Key performance indicators
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #00FFFF; text-align: center;">
            <div style="color: #00FFFF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">TEST ACCURACY</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">96.38%</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #FF00FF; text-align: center;">
            <div style="color: #FF00FF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">PRECISION</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">97.5%</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #00FFFF; text-align: center;">
            <div style="color: #00FFFF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">RECALL</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">96.4%</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown("""
        <div style="background: #111111; padding: 1.5rem; border-radius: 10px; border: 1px solid #FF00FF; text-align: center;">
            <div style="color: #FF00FF; font-size: 0.9rem; font-weight: 500; margin-bottom: 0.5rem;">F1 SCORE</div>
            <div style="color: #FFFFFF; font-size: 2rem; font-weight: 700;">96.0%</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Two-column layout for confusion matrix and performance chart
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### CONFUSION MATRIX ANALYSIS")

        # Better aligned table
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
            <table style="width: 100%; color: #FFFFFF; border-collapse: collapse;">
                <thead>
                    <tr style="border-bottom: 2px solid #FF00FF;">
                        <th style="text-align: left; padding: 1rem; color: #FF00FF; font-weight: 600;">METRIC</th>
                        <th style="text-align: center; padding: 1rem; color: #00FFFF; font-weight: 600;">COUNT</th>
                        <th style="text-align: center; padding: 1rem; color: #FF00FF; font-weight: 600;">PERCENTAGE</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom: 1px solid #333333;">
                        <td style="padding: 0.8rem; color: #FFFFFF;">True Normal</td>
                        <td style="text-align: center; padding: 0.8rem; color: #00FFFF; font-weight: 600;">18,099</td>
                        <td style="text-align: center; padding: 0.8rem; color: #00FFFF;">82.7%</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #333333;">
                        <td style="padding: 0.8rem; color: #FFFFFF;">False Positive</td>
                        <td style="text-align: center; padding: 0.8rem; color: #FF6B6B; font-weight: 600;">19</td>
                        <td style="text-align: center; padding: 0.8rem; color: #FF6B6B;">0.1%</td>
                    </tr>
                    <tr style="border-bottom: 1px solid #333333;">
                        <td style="padding: 0.8rem; color: #FFFFFF;">False Negative</td>
                        <td style="text-align: center; padding: 0.8rem; color: #FF6B6B; font-weight: 600;">774</td>
                        <td style="text-align: center; padding: 0.8rem; color: #FF6B6B;">3.5%</td>
                    </tr>
                    <tr>
                        <td style="padding: 0.8rem; color: #FFFFFF;">True Abnormal</td>
                        <td style="text-align: center; padding: 0.8rem; color: #00FFFF; font-weight: 600;">3,000</td>
                        <td style="text-align: center; padding: 0.8rem; color: #00FFFF;">13.7%</td>
                    </tr>
                </tbody>
            </table>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("### PERFORMANCE VISUALIZATION")

        # Performance metrics chart
        if PLOTLY_AVAILABLE:
            metrics_data = {
                'Class': ['Normal', 'Abnormal'],
                'Precision': [0.96, 0.99],
                'Recall': [1.00, 0.79],
                'F1-Score': [0.98, 0.88]
            }

            fig = go.Figure()

            fig.add_trace(go.Bar(
                name='Precision',
                x=metrics_data['Class'],
                y=metrics_data['Precision'],
                marker_color='#FF00FF',
                text=[f'{val:.0%}' for val in metrics_data['Precision']],
                textposition='auto',
            ))

            fig.add_trace(go.Bar(
                name='Recall',
                x=metrics_data['Class'],
                y=metrics_data['Recall'],
                marker_color='#00FFFF',
                text=[f'{val:.0%}' for val in metrics_data['Recall']],
                textposition='auto',
            ))

            fig.add_trace(go.Bar(
                name='F1-Score',
                x=metrics_data['Class'],
                y=metrics_data['F1-Score'],
                marker_color='#8000FF',
                text=[f'{val:.0%}' for val in metrics_data['F1-Score']],
                textposition='auto',
            ))

            fig.update_layout(
                title=dict(
                    text="Class-wise Performance Metrics",
                    font=dict(color='#FFFFFF', size=16),
                    x=0.5
                ),
                xaxis=dict(
                    title='Classification Class',
                    color='#FFFFFF',
                    title_font=dict(color='#00FFFF')
                ),
                yaxis=dict(
                    title='Performance Score',
                    range=[0, 1.1],
                    color='#FFFFFF',
                    title_font=dict(color='#00FFFF')
                ),
                plot_bgcolor='#000000',
                paper_bgcolor='#000000',
                font=dict(color='#FFFFFF'),
                height=400,
                barmode='group',
                legend=dict(
                    font=dict(color='#FFFFFF'),
                    bgcolor='rgba(0,0,0,0.5)'
                )
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            # Fallback display for metrics
            st.markdown("""
            <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #333333;">
                <h4 style="color: #FF00FF; margin-bottom: 1rem;">NORMAL CLASS</h4>
                <div style="color: #FFFFFF; line-height: 1.8; margin-bottom: 1.5rem;">
                    <div style="display: flex; justify-content: space-between;">
                        <span>Precision:</span> <span style="color: #00FFFF;">96%</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span>Recall:</span> <span style="color: #00FFFF;">100%</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span>F1-Score:</span> <span style="color: #00FFFF;">98%</span>
                    </div>
                </div>

                <h4 style="color: #FF00FF; margin-bottom: 1rem;">ABNORMAL CLASS</h4>
                <div style="color: #FFFFFF; line-height: 1.8;">
                    <div style="display: flex; justify-content: space-between;">
                        <span>Precision:</span> <span style="color: #FF00FF;">99%</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span>Recall:</span> <span style="color: #FF00FF;">79%</span>
                    </div>
                    <div style="display: flex; justify-content: space-between;">
                        <span>F1-Score:</span> <span style="color: #FF00FF;">88%</span>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Model insights
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("### SYSTEM ANALYSIS")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #00FFFF;">
            <h4 style="color: #00FFFF; margin-bottom: 1.5rem;">STRENGTHS</h4>
            <ul style="color: #FFFFFF; line-height: 1.8; margin: 0; padding-left: 1.2rem;">
                <li>High overall classification accuracy (96.38%)</li>
                <li>Perfect normal case detection (100% recall)</li>
                <li>Reliable abnormal case identification (99% precision)</li>
                <li>Fast inference performance (&lt; 1 second)</li>
                <li>Robust feature processing (187 ECG points)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div style="background: #111111; padding: 2rem; border-radius: 10px; border: 1px solid #FF00FF;">
            <h4 style="color: #FF00FF; margin-bottom: 1.5rem;">OPTIMIZATION AREAS</h4>
            <ul style="color: #FFFFFF; line-height: 1.8; margin: 0; padding-left: 1.2rem;">
                <li>Improve abnormal case recall (currently 79%)</li>
                <li>Address class imbalance effects in training</li>
                <li>Enhance feature engineering for edge cases</li>
                <li>Consider ensemble methods for better performance</li>
                <li>Implement deep learning approaches for complex patterns</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()