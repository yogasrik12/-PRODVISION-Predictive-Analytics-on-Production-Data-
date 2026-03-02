import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

class ProductionVisualizations:
    def __init__(self):
        pass
    
    def create_production_dashboard(self, df, selected_machine='Machine1'):
        """Create production dashboard visualization"""
        try:
            # Create subplots
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=(
                    'Production Output Over Time', 
                    f'{selected_machine} Temperature',
                    f'{selected_machine} Pressure',
                    'Motor RPM vs Amperage'
                ),
                vertical_spacing=0.12,
                horizontal_spacing=0.1
            )
            
            # Plot 1: Production Output
            output_cols = [col for col in df.columns if 'Output' in col and 'Actual' in col]
            if output_cols:
                fig.add_trace(
                    go.Scatter(
                        x=df['time_stamp'], 
                        y=df[output_cols[0]],
                        mode='lines',
                        name='Production Output',
                        line=dict(color='blue')
                    ),
                    row=1, col=1
                )
            
            # Plot 2: Temperature
            temp_col = f'{selected_machine}.MaterialTemperature.U.Actual'
            if temp_col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df['time_stamp'], 
                        y=df[temp_col],
                        mode='lines',
                        name='Temperature',
                        line=dict(color='red')
                    ),
                    row=1, col=2
                )
            
            # Plot 3: Pressure
            pressure_col = f'{selected_machine}.MaterialPressure.U.Actual'
            if pressure_col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df['time_stamp'], 
                        y=df[pressure_col],
                        mode='lines',
                        name='Pressure',
                        line=dict(color='green')
                    ),
                    row=2, col=1
                )
            
            # Plot 4: Motor metrics
            rpm_col = f'{selected_machine}.MotorRPM.C.Actual'
            amp_col = f'{selected_machine}.MotorAmperage.U.Actual'
            if rpm_col in df.columns and amp_col in df.columns:
                fig.add_trace(
                    go.Scatter(
                        x=df[rpm_col], 
                        y=df[amp_col],
                        mode='markers',
                        name='RPM vs Amperage',
                        marker=dict(color='orange', size=6)
                    ),
                    row=2, col=2
                )
            
            fig.update_layout(
                height=600,
                showlegend=True,
                title_text="Production Dashboard",
                title_x=0.5
            )
            
            return fig
            
        except Exception as e:
            # Return a simple figure if detailed one fails
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df['time_stamp'],
                y=df.iloc[:, 1] if len(df.columns) > 1 else range(len(df)),
                mode='lines',
                name='Production Data'
            ))
            fig.update_layout(title="Basic Production Overview")
            return fig
    
    def create_forecast_plot(self, historical_data, predictions, future_dates, target_column):
        """Create forecast visualization"""
        fig = go.Figure()
        
        # Historical data
        fig.add_trace(go.Scatter(
            x=historical_data['time_stamp'],
            y=historical_data[target_column],
            mode='lines',
            name='Historical Data',
            line=dict(color='blue')
        ))
        
        # Predictions
        fig.add_trace(go.Scatter(
            x=future_dates,
            y=predictions,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='red', dash='dash')
        ))
        
        fig.update_layout(
            title=f"Production Forecast - {target_column}",
            xaxis_title="Date",
            yaxis_title="Value",
            showlegend=True
        )
        
        return fig
    
    def create_correlation_heatmap(self, df, max_columns=20):
        """Create correlation heatmap"""
        # Select only numeric columns
        numeric_df = df.select_dtypes(include=[np.number])
        
        # Limit to top columns for performance
        if len(numeric_df.columns) > max_columns:
            numeric_df = numeric_df.iloc[:, :max_columns]
        
        corr_matrix = numeric_df.corr()
        
        fig = px.imshow(
            corr_matrix,
            title="Feature Correlation Heatmap",
            aspect="auto",
            color_continuous_scale='RdBu_r'
        )
        
        return fig
    
    def create_anomaly_detection_plot(self, df, anomalies):
        """Create anomaly detection visualization"""
        fig = go.Figure()
        
        # Find a key metric to plot
        output_cols = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        if output_cols:
            key_metric = output_cols[0]
            
            # Plot normal data
            fig.add_trace(go.Scatter(
                x=df['time_stamp'],
                y=df[key_metric],
                mode='lines',
                name='Normal',
                line=dict(color='blue')
            ))
            
            # Highlight anomalies if available
            if 'anomaly_points' in anomalies and key_metric in anomalies['anomaly_points']:
                anomaly_points = anomalies['anomaly_points'][key_metric]
                if len(anomaly_points) > 0:
                    fig.add_trace(go.Scatter(
                        x=df.loc[anomaly_points, 'time_stamp'],
                        y=df.loc[anomaly_points, key_metric],
                        mode='markers',
                        name='Anomalies',
                        marker=dict(color='red', size=8, symbol='x')
                    ))
        
        fig.update_layout(
            title="Anomaly Detection Results",
            xaxis_title="Time",
            yaxis_title="Value"
        )
        
        return fig