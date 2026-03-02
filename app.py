import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# Import our custom modules
from utils.data_loader import DataLoader
from utils.visualizations import ProductionVisualizations
from models.production_predictor import AdvancedProductionPredictor
from models.anomaly_detector import ProductionAnomalyDetector

# Page configuration
st.set_page_config(
    page_title="ProdVision - Intelligent Production Insights",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .risk-low { 
        color: #00cc96; 
        font-weight: bold;
        font-size: 1.2em;
    }
    .risk-medium { 
        color: #ffa500; 
        font-weight: bold;
        font-size: 1.2em;
    }
    .risk-high { 
        color: #ef553b; 
        font-weight: bold;
        font-size: 1.2em;
    }
    .risk-critical {
        color: #dc2626;
        font-weight: bold;
        font-size: 1.2em;
    }
    .sidebar-info {
        background-color: #e6f3ff;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 10px;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Initialize session state variables"""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'data' not in st.session_state:
        st.session_state.data = None
    if 'data_loader' not in st.session_state:
        st.session_state.data_loader = None
    if 'predictor' not in st.session_state:
        st.session_state.predictor = AdvancedProductionPredictor()
    if 'anomaly_detector' not in st.session_state:
        st.session_state.anomaly_detector = ProductionAnomalyDetector()
    if 'visualizer' not in st.session_state:
        st.session_state.visualizer = ProductionVisualizations()
    if 'last_analysis' not in st.session_state:
        st.session_state.last_analysis = None

def load_data_section():
    """Data loading section"""
    st.sidebar.title("📁 Data Configuration")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Upload Production Data", 
        type=['csv'],
        help="Upload your continuous_factory_process.csv file"
    )
    
    if uploaded_file is not None:
        try:
            # Reset session state when new file is uploaded
            if st.session_state.data_loaded:
                st.session_state.data_loaded = False
                st.session_state.data = None
                st.session_state.last_analysis = None
            
            data_loader = DataLoader()
            df = data_loader.load_csv(uploaded_file)
            
            if df is not None:
                st.session_state.data = df
                st.session_state.data_loaded = True
                st.session_state.data_loader = data_loader
                
                # Show data info
                data_info = data_loader.get_data_info()
                
                st.sidebar.success("✅ Data loaded successfully!")
                
                # Enhanced data information display
                st.sidebar.markdown("""
                <div class="sidebar-info">
                    <h4>📊 Dataset Information</h4>
                </div>
                """, unsafe_allow_html=True)
                
                col1, col2 = st.sidebar.columns(2)
                with col1:
                    st.metric("Rows", f"{data_info['shape'][0]:,}")
                    st.metric("Duration", f"{data_info['duration_days']} days")
                with col2:
                    st.metric("Columns", data_info['shape'][1])
                    st.metric("Time Range", f"{data_info['time_range']['start'].split()[0]}")
                
                # Show column categories
                categories = data_loader.get_column_categories()
                
                st.sidebar.markdown("""
                <div class="sidebar-info">
                    <h4>🔧 Metrics Categories</h4>
                </div>
                """, unsafe_allow_html=True)
                
                for category, columns in categories.items():
                    if columns and len(columns) > 0:
                        st.sidebar.write(f"• **{category.replace('_', ' ').title()}**: {len(columns)}")
                
            else:
                st.sidebar.error("❌ Failed to load data")
                
        except Exception as e:
            st.sidebar.error(f"❌ Error loading data: {str(e)}")
            st.sidebar.markdown("""
            <div class="sidebar-info">
                <h4>💡 Troubleshooting Tips</h4>
                <ul>
                <li>Ensure your CSV has a 'time_stamp' column</li>
                <li>Check that the file is not corrupted</li>
                <li>Verify timestamp format: YYYY-MM-DD HH:MM:SS</li>
                <li>Ensure file encoding is UTF-8</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.sidebar.info("👆 Please upload your production data CSV file")
        st.sidebar.markdown("""
        <div class="sidebar-info">
            <h4>📋 Expected CSV Format</h4>
            <ul>
            <li><strong>Required:</strong> 'time_stamp' column</li>
            <li><strong>Format:</strong> YYYY-MM-DD HH:MM:SS</li>
            <li><strong>Machine data:</strong> Machine1.*, Machine2.*, etc.</li>
            <li><strong>Output metrics:</strong> Stage1.Output.*, etc.</li>
            <li><strong>Example:</strong> continuous_factory_process.csv</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

def get_risk_icon(risk_level):
    """Get icon and color for risk level"""
    risk_config = {
        'LOW': {'icon': '✅', 'color': 'risk-low', 'text': 'LOW'},
        'MEDIUM': {'icon': '⚠️', 'color': 'risk-medium', 'text': 'MEDIUM'},
        'HIGH': {'icon': '🚨', 'color': 'risk-high', 'text': 'HIGH'},
        'CRITICAL': {'icon': '🔥', 'color': 'risk-critical', 'text': 'CRITICAL'}
    }
    return risk_config.get(risk_level, risk_config['LOW'])

def create_main_dashboard():
    """Create the main production dashboard"""
    st.markdown('<h1 class="main-header">🏭 ProdVision - Intelligent Production Insights</h1>', 
               unsafe_allow_html=True)
    
    if not st.session_state.data_loaded:
        st.warning("📁 Please upload data in the sidebar to begin analysis")
        st.info("""
        **To get started:**
        1. Use the sidebar to upload your production data CSV file
        2. Ensure the file contains timestamp and machine metrics
        3. Wait for data validation to complete
        4. Explore the different analysis tabs
        """)
        return
    
    df = st.session_state.data
    
    # Sidebar controls
    st.sidebar.title("🎛️ Dashboard Controls")
    
    # Date range selector
    min_date = df['time_stamp'].min().date()
    max_date = df['time_stamp'].max().date()
    
    col1, col2 = st.sidebar.columns(2)
    with col1:
        start_date = st.date_input("Start Date", min_date)
    with col2:
        end_date = st.date_input("End Date", max_date)
    
    # Filter data
    filtered_df = df[
        (df['time_stamp'].dt.date >= start_date) & 
        (df['time_stamp'].dt.date <= end_date)
    ]
    
    if len(filtered_df) == 0:
        st.error("❌ No data available for selected date range. Please adjust the dates.")
        return
    
    # Machine selection
    machines = ['Machine1', 'Machine2', 'Machine3']
    selected_machine = st.sidebar.selectbox("Select Machine", machines)
    
    # Quick analysis button
    if st.sidebar.button("🔄 Quick Analysis", type="secondary"):
        with st.spinner("Running quick analysis..."):
            st.session_state.last_analysis = st.session_state.anomaly_detector.get_anomaly_summary(filtered_df)
    
    # Main metrics
    st.subheader("📊 Production Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        # Find output column - use first available output column
        output_cols = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        if output_cols:
            avg_output = filtered_df[output_cols[0]].mean()
            st.metric("Average Output", f"{avg_output:.2f}")
        else:
            st.metric("Average Output", "N/A")
    
    with col2:
        temp_col = f'{selected_machine}.MaterialTemperature.U.Actual'
        if temp_col in filtered_df.columns:
            max_temp = filtered_df[temp_col].max()
            st.metric("Max Temperature", f"{max_temp:.1f}°C")
        else:
            st.metric("Max Temperature", "N/A")
    
    with col3:
        pressure_col = f'{selected_machine}.MaterialPressure.U.Actual'
        if pressure_col in filtered_df.columns:
            avg_pressure = filtered_df[pressure_col].mean()
            st.metric("Avg Pressure", f"{avg_pressure:.1f} Pa")
        else:
            st.metric("Avg Pressure", "N/A")
    
    with col4:
        # Anomaly risk assessment
        if st.session_state.last_analysis:
            risk_level = st.session_state.last_analysis['risk_level']
        else:
            # Quick risk assessment
            risk_data = st.session_state.anomaly_detector.get_anomaly_summary(filtered_df)
            risk_level = risk_data['risk_level']
        
        risk_config = get_risk_icon(risk_level)
        st.metric(
            "Risk Level", 
            f"{risk_config['icon']} {risk_config['text']}"
        )
        st.markdown(f"<p class='{risk_config['color']}' style='text-align: center; margin-top: -20px;'>Current Status</p>", 
                   unsafe_allow_html=True)
    
    # Additional metrics row
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        rpm_col = f'{selected_machine}.MotorRPM.C.Actual'
        if rpm_col in filtered_df.columns:
            avg_rpm = filtered_df[rpm_col].mean()
            st.metric("Avg Motor RPM", f"{avg_rpm:.1f}")
        else:
            st.metric("Avg Motor RPM", "N/A")
    
    with col2:
        amp_col = f'{selected_machine}.MotorAmperage.U.Actual'
        if amp_col in filtered_df.columns:
            avg_amp = filtered_df[amp_col].mean()
            st.metric("Avg Amperage", f"{avg_amp:.1f}A")
        else:
            st.metric("Avg Amperage", "N/A")
    
    with col3:
        # Data density
        total_hours = (filtered_df['time_stamp'].max() - filtered_df['time_stamp'].min()).total_seconds() / 3600
        data_points_per_hour = len(filtered_df) / max(total_hours, 1)
        st.metric("Data Frequency", f"{data_points_per_hour:.1f}/hour")
    
    with col4:
        # Output stability
        if output_cols:
            output_std = filtered_df[output_cols[0]].std()
            st.metric("Output Stability", f"σ={output_std:.2f}")
        else:
            st.metric("Output Stability", "N/A")
    
    # Production Dashboard Visualization
    st.subheader("📈 Real-time Production Dashboard")
    
    try:
        dashboard_fig = st.session_state.visualizer.create_production_dashboard(
            filtered_df, selected_machine
        )
        st.plotly_chart(dashboard_fig, use_container_width=True)
    except Exception as e:
        st.error(f"❌ Error creating dashboard: {str(e)}")
        # Create a simple fallback visualization
        st.info("Creating basic visualization...")
        try:
            # Simple time series plot
            if output_cols:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=filtered_df['time_stamp'],
                    y=filtered_df[output_cols[0]],
                    mode='lines',
                    name='Production Output'
                ))
                fig.update_layout(
                    title="Production Output Over Time",
                    xaxis_title="Time",
                    yaxis_title="Output"
                )
                st.plotly_chart(fig, use_container_width=True)
        except Exception as e2:
            st.error(f"Could not create fallback visualization: {e2}")
    
    return filtered_df

def prediction_section(df):
    """Production prediction section with better error handling"""
    st.subheader("🔮 AI Production Forecasting")
    
    if not st.session_state.data_loaded:
        st.warning("Please load data first in the Dashboard tab")
        return
    
    # Debug info
    with st.expander("🔍 Debug Info", expanded=False):
        st.write("Available output columns:")
        output_columns = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        st.write(output_columns[:10])  # Show first 10
        
        st.write("Data sample for prediction:")
        st.write(df[['time_stamp'] + output_columns[:2]].head() if output_columns else df.head())
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("""
        <div class="sidebar-info">
            <h4>🤖 Prediction Settings</h4>
        </div>
        """, unsafe_allow_html=True)
        
        prediction_days = st.slider("Forecast Period", 1, 14, 7)
        
        # Available output columns
        output_columns = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        if not output_columns:
            st.warning("No output columns found. Using first numeric column.")
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            output_columns = numeric_cols[:2] if len(numeric_cols) >= 2 else numeric_cols
        
        target_column = st.selectbox("Target Metric", output_columns[:5])
        
        if st.button("🚀 Generate Forecast", type="primary"):
            with st.spinner("🤖 Training AI model and generating predictions..."):
                try:
                    # Show what we're working with
                    st.info(f"Training model on: {target_column}")
                    st.write(f"Data shape: {df.shape}")
                    st.write(f"Target stats - Mean: {df[target_column].mean():.2f}, Std: {df[target_column].std():.2f}")
                    
                    predictor = st.session_state.predictor
                    
                    # Train model with progress
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Preparing features...")
                    progress_bar.progress(20)
                    
                    if predictor.train(df, target_column):
                        progress_bar.progress(60)
                        status_text.text("Model trained! Generating predictions...")
                        
                        model_info = predictor.get_model_info()
                        st.success(f"✅ Model trained successfully!")
                        st.info(f"**Best Model:** {model_info.get('best_model', 'N/A')}")
                        st.info(f"**MAE Score:** {model_info.get('mae_score', 'N/A'):.4f}")
                        
                        progress_bar.progress(80)
                        
                        predictions = predictor.predict(df, prediction_days)
                        
                        if predictions is not None:
                            progress_bar.progress(100)
                            status_text.text("Complete!")
                            
                            # Create forecast timeline
                            last_date = df['time_stamp'].iloc[-1]
                            future_dates = pd.date_range(
                                start=last_date + pd.Timedelta(days=1),
                                periods=prediction_days,
                                freq='D'
                            )
                            
                            # Display forecast visualization
                            st.subheader("📈 Forecast Results")
                            forecast_fig = st.session_state.visualizer.create_forecast_plot(
                                df, predictions, future_dates, target_column
                            )
                            st.plotly_chart(forecast_fig, use_container_width=True)
                            
                            # Prediction insights
                            current_value = df[target_column].iloc[-1]
                            predicted_change = ((predictions[0] - current_value) / current_value) * 100
                            
                            st.subheader("📊 Prediction Insights")
                            
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Current Value", f"{current_value:.2f}")
                            
                            with col2:
                                st.metric("Tomorrow's Forecast", f"{predictions[0]:.2f}",
                                         delta=f"{predicted_change:.1f}%")
                            
                            with col3:
                                trend = "📈 Increasing" if predicted_change > 0 else "📉 Decreasing"
                                st.metric("Trend", trend)
                            
                            with col4:
                                confidence = min(95, max(70, 100 - abs(predicted_change)))
                                st.metric("Confidence", f"{confidence:.0f}%")
                            
                            # Forecast table
                            st.subheader("📅 Detailed Forecast")
                            forecast_data = {
                                'Date': future_dates.strftime('%Y-%m-%d'),
                                'Predicted Value': [f"{p:.2f}" for p in predictions],
                                'Change %': [f"{((p - current_value) / current_value * 100):.1f}%" for p in predictions]
                            }
                            forecast_df = pd.DataFrame(forecast_data)
                            st.dataframe(forecast_df, hide_index=True)
                            
                        else:
                            st.error("❌ Prediction generation failed")
                            st.info("This might be due to insufficient data patterns for forecasting.")
                    
                    else:
                        st.error("❌ Model training failed")
                        st.info("""
                        **Possible reasons:**
                        - Insufficient data variation
                        - Too many missing values
                        - Data doesn't contain meaningful patterns
                        - Try selecting a different target metric
                        """)
                        
                except Exception as e:
                    st.error(f"❌ Prediction error: {str(e)}")
                    st.info("Check the debug info above for more details.")
                    
                finally:
                    # Clean up progress indicators
                    if 'progress_bar' in locals():
                        progress_bar.empty()
                    if 'status_text' in locals():
                        status_text.empty()

def anomaly_detection_section(df):
    """Anomaly detection section with better error handling"""
    st.subheader("🚨 Smart Anomaly Detection")
    
    if not st.session_state.data_loaded:
        st.warning("Please load data first in the Dashboard tab")
        return
    
    # Debug info
    with st.expander("🔍 Debug Info", expanded=False):
        st.write("Data overview for anomaly detection:")
        st.write(f"- Shape: {df.shape}")
        st.write(f"- Numeric columns: {len(df.select_dtypes(include=[np.number]).columns)}")
        st.write(f"- Time range: {df['time_stamp'].min()} to {df['time_stamp'].max()}")
        
        # Show sample of key metrics
        key_metrics = [col for col in df.columns if any(x in col for x in ['Output', 'Temperature', 'Pressure', 'Motor'])]
        if key_metrics:
            st.write("Sample of key metrics:")
            st.write(df[key_metrics[:3] + ['time_stamp']].head())
    
    col1, col2 = st.columns([3, 1])
    
    with col2:
        st.markdown("""
        <div class="sidebar-info">
            <h4>🔍 Analysis Settings</h4>
        </div>
        """, unsafe_allow_html=True)
        
        analysis_type = st.selectbox("Analysis Depth", 
                                   ["Quick Scan", "Comprehensive Analysis"])
        
        # Sample size for testing
        use_sample = st.checkbox("Use sample data (faster)", value=True)
        
        if st.button("🔍 Run Anomaly Analysis", type="primary"):
            with st.spinner("Analyzing production data for anomalies..."):
                try:
                    # Use sample data for faster testing if requested
                    analysis_df = df.sample(min(1000, len(df))) if use_sample else df
                    
                    st.info(f"Analyzing {len(analysis_df)} records...")
                    
                    # Progress tracking
                    progress_bar = st.progress(0)
                    status_text = st.empty()
                    
                    status_text.text("Running statistical analysis...")
                    progress_bar.progress(30)
                    
                    if analysis_type == "Quick Scan":
                        anomalies = st.session_state.anomaly_detector.get_anomaly_summary(analysis_df)
                        st.session_state.last_analysis = anomalies
                    else:
                        status_text.text("Running comprehensive analysis...")
                        progress_bar.progress(60)
                        anomalies = st.session_state.anomaly_detector.comprehensive_anomaly_detection(analysis_df)
                        st.session_state.last_analysis = anomalies
                    
                    progress_bar.progress(90)
                    status_text.text("Generating report...")
                    
                    # Display results
                    display_anomaly_results(anomalies, analysis_df, analysis_type)
                    
                    progress_bar.progress(100)
                    status_text.text("Analysis complete!")
                    
                except Exception as e:
                    st.error(f"❌ Anomaly detection error: {str(e)}")
                    st.info("""
                    **Troubleshooting tips:**
                    - Try using 'Quick Scan' instead of 'Comprehensive Analysis'
                    - Enable 'Use sample data' for faster processing
                    - Check if your data contains numeric values
                    - Ensure timestamp column is properly formatted
                    """)
                    
                finally:
                    # Clean up
                    if 'progress_bar' in locals():
                        progress_bar.empty()
                    if 'status_text' in locals():
                        status_text.empty()

def display_anomaly_results(anomalies, df, analysis_type="Quick Scan"):
    """Display anomaly detection results"""
    
    if 'error' in anomalies:
        st.error(f"Analysis error: {anomalies['error']}")
        return
    
    # Summary cards
    st.subheader("📊 Anomaly Summary")
    
    if analysis_type == "Quick Scan":
        col1, col2, col3 = st.columns(3)
        
        with col1:
            total_anomalies = anomalies.get('total_anomalies', 0)
            st.metric("Total Anomalies", total_anomalies)
        
        with col2:
            machine_warnings = anomalies.get('machine_warnings', 0)
            st.metric("Machine Warnings", machine_warnings)
        
        with col3:
            risk_level = anomalies.get('risk_level', 'UNKNOWN')
            risk_config = get_risk_icon(risk_level)
            st.metric("Risk Level", f"{risk_config['icon']} {risk_config['text']}")
        
        # Quick recommendations
        if risk_level in ['HIGH', 'CRITICAL']:
            st.error("🚨 Immediate attention required! Check detailed report below.")
        elif risk_level == 'MEDIUM':
            st.warning("⚠️ Monitor closely. Some issues detected.")
        else:
            st.success("✅ System operating normally.")
            
    else:  # Comprehensive Analysis
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            statistical_anomalies = anomalies['summary']['total_statistical_anomalies']
            st.metric("Statistical Anomalies", statistical_anomalies)
        
        with col2:
            machine_warnings = anomalies['summary']['machine_warnings_count']
            st.metric("Machine Warnings", machine_warnings)
        
        with col3:
            downtime_events = anomalies['summary']['downtime_events_count']
            st.metric("Downtime Events", downtime_events)
        
        with col4:
            risk_level = anomalies['summary']['overall_risk_level']
            risk_config = get_risk_icon(risk_level)
            st.metric("Risk Level", f"{risk_config['icon']} {risk_config['text']}")
        
        # Anomaly visualization
        st.subheader("📈 Anomaly Visualization")
        try:
            anomaly_fig = st.session_state.visualizer.create_anomaly_detection_plot(df, anomalies)
            st.plotly_chart(anomaly_fig, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not create anomaly visualization: {e}")
            # Create simple visualization
            try:
                output_cols = [col for col in df.columns if 'Output' in col and 'Actual' in col]
                if output_cols:
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=df['time_stamp'],
                        y=df[output_cols[0]],
                        mode='lines',
                        name='Production Output'
                    ))
                    fig.update_layout(title="Production Output (Anomaly Context)")
                    st.plotly_chart(fig, use_container_width=True)
            except:
                pass
        
        # Detailed anomalies
        with st.expander("📋 Detailed Anomaly Report", expanded=True):
            if anomalies.get('statistical_anomalies'):
                st.subheader("📊 Statistical Anomalies")
                for metric, data in anomalies['statistical_anomalies'].items():
                    with st.container():
                        col1, col2 = st.columns([3, 1])
                        with col1:
                            st.write(f"**{metric}**")
                        with col2:
                            st.write(f"**{data['count']} anomalies**")
                        
                        # Show examples if available
                        if data.get('examples'):
                            example_df = pd.DataFrame(data['examples'])
                            st.dataframe(example_df, hide_index=True)
            
            if anomalies.get('machine_warnings'):
                st.subheader("⚙️ Machine Warnings")
                for warning_id, warning_data in anomalies['machine_warnings'].items():
                    if isinstance(warning_data, dict):
                        st.error(f"❌ {warning_data.get('message', warning_id)}")
                    else:
                        st.error(f"❌ {warning_data}")
            
            if anomalies.get('downtime_events'):
                st.subheader("⏸️ Downtime Events")
                for timestamp, reason in anomalies['downtime_events']:
                    st.warning(f"⏰ {timestamp}: {reason}")

def data_analysis_section(df):
    """Data analysis section"""
    st.subheader("📋 Advanced Data Analysis")
    
    if not st.session_state.data_loaded:
        st.warning("Please load data first in the Dashboard tab")
        return
    
    # Data overview
    st.subheader("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    
    with col2:
        date_range = f"{df['time_stamp'].min().strftime('%Y-%m-%d')} to {df['time_stamp'].max().strftime('%Y-%m-%d')}"
        st.metric("Date Range", date_range)
    
    with col3:
        st.metric("Data Columns", len(df.columns))
    
    with col4:
        duration = (df['time_stamp'].max() - df['time_stamp'].min())
        st.metric("Duration", f"{duration.days}d {duration.seconds//3600}h")
    
    # Correlation analysis
    st.subheader("🔄 Feature Correlation Analysis")
    
    try:
        corr_fig = st.session_state.visualizer.create_correlation_heatmap(df)
        st.plotly_chart(corr_fig, use_container_width=True)
        
        st.info("""
        **Correlation Interpretation:**
        - 🔴 Red: Strong positive correlation (values move together)
        - 🔵 Blue: Strong negative correlation (values move opposite)
        - ⚪ White: No correlation
        """)
    except Exception as e:
        st.warning(f"Could not create correlation heatmap: {e}")
    
    # Data exploration tabs
    tab1, tab2, tab3 = st.tabs(["📄 Data Preview", "🔍 Column Analysis", "📈 Basic Statistics"])
    
    with tab1:
        st.subheader("👀 Data Preview")
        
        preview_rows = st.slider("Number of rows to display", 5, 50, 10)
        st.dataframe(df.head(preview_rows), use_container_width=True)
        
        # Data info
        st.subheader("📋 Data Information")
        st.write(f"**Shape:** {df.shape}")
        st.write(f"**Memory usage:** {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        # Data types
        st.subheader("🔧 Data Types")
        dtype_info = df.dtypes.value_counts()
        for dtype, count in dtype_info.items():
            st.write(f"- **{dtype}:** {count} columns")
    
    with tab2:
        st.subheader("🔍 Column Information")
        
        if st.session_state.data_loader:
            categories = st.session_state.data_loader.get_column_categories()
            
            for category, columns in categories.items():
                if columns:
                    with st.expander(f"{category.replace('_', ' ').title()} ({len(columns)} columns)"):
                        for col in columns:
                            col1, col2, col3 = st.columns([3, 1, 1])
                            with col1:
                                st.write(f"`{col}`")
                            with col2:
                                st.write(f"Type: `{df[col].dtype}`")
                            with col3:
                                missing = df[col].isna().sum()
                                if missing > 0:
                                    st.error(f"Missing: {missing}")
                                else:
                                    st.success("No missing")
    
    with tab3:
        st.subheader("📈 Basic Statistics")
        
        # Numeric columns statistics
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) > 0:
            selected_stats_col = st.selectbox("Select column for detailed statistics", numeric_cols)
            
            if selected_stats_col in df.columns:
                col_stats = df[selected_stats_col].describe()
                st.dataframe(col_stats, use_container_width=True)
                
                # Additional stats
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Variance", f"{df[selected_stats_col].var():.2f}")
                with col2:
                    st.metric("Skewness", f"{df[selected_stats_col].skew():.2f}")
                with col3:
                    st.metric("Kurtosis", f"{df[selected_stats_col].kurtosis():.2f}")
                with col4:
                    st.metric("Missing", f"{df[selected_stats_col].isna().sum()}")

def main():
    """Main application function"""
    initialize_session_state()
    load_data_section()
    
    # Create tabs for different functionalities
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Dashboard", "🔮 Predictions", "🚨 Anomalies", "📋 Analysis"])
    
    with tab1:
        filtered_df = create_main_dashboard()
    
    with tab2:
        if st.session_state.data_loaded:
            prediction_section(st.session_state.data)
        else:
            st.warning("Please load data first in the Dashboard tab")
    
    with tab3:
        if st.session_state.data_loaded:
            anomaly_detection_section(st.session_state.data)
        else:
            st.warning("Please load data first in the Dashboard tab")
    
    with tab4:
        if st.session_state.data_loaded:
            data_analysis_section(st.session_state.data)
        else:
            st.warning("Please load data first in the Dashboard tab")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "🏭 ProdVision - Intelligent Production Insights Dashboard | "
        "Built with Streamlit & Machine Learning"
        "</div>",
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()