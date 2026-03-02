import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class ProductionAnomalyDetector:
    def __init__(self):
        self.models = {
            'isolation_forest': IsolationForest(contamination=0.1, random_state=42),
            'dbscan': DBSCAN(eps=0.5, min_samples=10)
        }
        self.scaler = StandardScaler()
        self.is_trained = False
        self.anomaly_threshold = 2.0
        
        # Configuration for different anomaly types
        self.thresholds = {
            'temperature_high': 100,
            'temperature_low': 20,
            'pressure_high': 500,
            'pressure_low': 50,
            'rpm_low': 5,
            'pressure_variance': 50
        }
        
    def prepare_anomaly_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare features for anomaly detection with better feature selection"""
        try:
            # Key production metrics
            production_metrics = [
                'Stage1.Output.Measurement0.U.Actual',
                'Stage1.Output.Measurement1.U.Actual',
                'Stage2.Output.Measurement0.U.Actual'
            ]
            
            # Machine health metrics
            machine_metrics = []
            for machine in ['Machine1', 'Machine2', 'Machine3']:
                machine_specific = [
                    f'{machine}.MotorAmperage.U.Actual',
                    f'{machine}.MotorRPM.C.Actual',
                    f'{machine}.MaterialPressure.U.Actual',
                    f'{machine}.MaterialTemperature.U.Actual',
                    f'{machine}.Zone1Temperature.C.Actual',
                    f'{machine}.Zone2Temperature.C.Actual'
                ]
                machine_metrics.extend([col for col in machine_specific if col in df.columns])
            
            # Combine all available metrics
            all_metrics = [col for col in (production_metrics + machine_metrics) if col in df.columns]
            
            if len(all_metrics) == 0:
                # Fallback to basic statistics if no specific columns found
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                all_metrics = numeric_cols[:8].tolist()  # Use first 8 numeric columns
            
            return df[all_metrics]
            
        except Exception as e:
            print(f"Error preparing features: {e}")
            return pd.DataFrame()
    
    def detect_statistical_anomalies(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """Detect anomalies using statistical methods (Z-score) with robust error handling"""
        try:
            if column not in df.columns:
                return pd.DataFrame()
                
            data = df[column].dropna()
            if len(data) < 2:  # Need at least 2 points for std calculation
                return pd.DataFrame()
            
            mean = data.mean()
            std = data.std()
            
            if std == 0 or np.isnan(std):  # Avoid division by zero and NaN
                return pd.DataFrame()
            
            z_scores = np.abs((data - mean) / std)
            anomalies = df.loc[z_scores > self.anomaly_threshold]
            
            return anomalies
            
        except Exception as e:
            print(f"Error in statistical anomaly detection for {column}: {e}")
            return pd.DataFrame()
    
    def detect_machine_failure_patterns(self, df: pd.DataFrame) -> Dict:
        """Detect potential machine failure patterns with comprehensive checks"""
        warnings_dict = {}
        
        try:
            for machine in ['Machine1', 'Machine2', 'Machine3']:
                # Temperature checks
                temp_col = f'{machine}.MaterialTemperature.U.Actual'
                if temp_col in df.columns:
                    max_temp = df[temp_col].max()
                    min_temp = df[temp_col].min()
                    
                    if max_temp > self.thresholds['temperature_high']:
                        warnings_dict[f'{machine}_high_temperature'] = {
                            'message': f"High temperature detected: {max_temp:.1f}°C",
                            'value': max_temp,
                            'threshold': self.thresholds['temperature_high']
                        }
                    
                    if min_temp < self.thresholds['temperature_low']:
                        warnings_dict[f'{machine}_low_temperature'] = {
                            'message': f"Low temperature detected: {min_temp:.1f}°C",
                            'value': min_temp,
                            'threshold': self.thresholds['temperature_low']
                        }
                
                # Pressure checks
                pressure_col = f'{machine}.MaterialPressure.U.Actual'
                if pressure_col in df.columns:
                    max_pressure = df[pressure_col].max()
                    pressure_std = df[pressure_col].std()
                    
                    if max_pressure > self.thresholds['pressure_high']:
                        warnings_dict[f'{machine}_high_pressure'] = {
                            'message': f"High pressure detected: {max_pressure:.1f} Pa",
                            'value': max_pressure,
                            'threshold': self.thresholds['pressure_high']
                        }
                    
                    if pressure_std > self.thresholds['pressure_variance']:
                        warnings_dict[f'{machine}_pressure_variance'] = {
                            'message': f"High pressure variance: {pressure_std:.1f}",
                            'value': pressure_std,
                            'threshold': self.thresholds['pressure_variance']
                        }
                
                # RPM checks
                rpm_col = f'{machine}.MotorRPM.C.Actual'
                if rpm_col in df.columns:
                    rpm_mean = df[rpm_col].mean()
                    if rpm_mean < self.thresholds['rpm_low']:
                        warnings_dict[f'{machine}_low_rpm'] = {
                            'message': f"Low RPM detected: {rpm_mean:.1f}",
                            'value': rpm_mean,
                            'threshold': self.thresholds['rpm_low']
                        }
                        
        except Exception as e:
            print(f"Error in machine failure pattern detection: {e}")
            
        return warnings_dict
    
    def detect_production_downtime(self, df: pd.DataFrame) -> List[Tuple[pd.Timestamp, str]]:
        """Detect potential production downtime periods with improved logic"""
        downtime_events = []
        
        try:
            output_col = 'Stage1.Output.Measurement0.U.Actual'
            if output_col not in df.columns:
                return downtime_events
            
            # Identify periods with zero or very low production
            low_production_threshold = df[output_col].quantile(0.1)  # Bottom 10%
            
            # Find consecutive low production periods (potential downtime)
            low_production_mask = df[output_col] <= low_production_threshold
            low_production_periods = df[low_production_mask]
            
            # Group consecutive low production periods
            if not low_production_periods.empty:
                low_production_periods = low_production_periods.sort_values('time_stamp')
                time_diffs = low_production_periods['time_stamp'].diff()
                
                # Identify groups of consecutive low production
                group_changes = (time_diffs > pd.Timedelta(minutes=10)) | time_diffs.isna()
                group_ids = group_changes.cumsum()
                
                for group_id in group_ids.unique():
                    group_data = low_production_periods[group_ids == group_id]
                    if len(group_data) >= 3:  # At least 3 consecutive low readings
                        start_time = group_data['time_stamp'].min()
                        end_time = group_data['time_stamp'].max()
                        avg_output = group_data[output_col].mean()
                        
                        downtime_events.append((
                            start_time,
                            f"Potential downtime: {start_time} to {end_time}, Avg output: {avg_output:.2f}"
                        ))
            
        except Exception as e:
            print(f"Error in production downtime detection: {e}")
        
        return downtime_events
    
    def detect_machine_correlation_anomalies(self, df: pd.DataFrame) -> Dict:
        """Detect anomalies based on correlation between machine metrics"""
        correlation_anomalies = {}
        
        try:
            # Check correlation between temperature and pressure for each machine
            for machine in ['Machine1', 'Machine2', 'Machine3']:
                temp_col = f'{machine}.MaterialTemperature.U.Actual'
                pressure_col = f'{machine}.MaterialPressure.U.Actual'
                
                if temp_col in df.columns and pressure_col in df.columns:
                    correlation = df[temp_col].corr(df[pressure_col])
                    
                    # If correlation is unexpectedly low or negative
                    if correlation < 0.3:  # Low correlation threshold
                        correlation_anomalies[f'{machine}_temp_pressure_correlation'] = {
                            'message': f"Low correlation between temperature and pressure: {correlation:.3f}",
                            'value': correlation,
                            'threshold': 0.3
                        }
                        
        except Exception as e:
            print(f"Error in correlation anomaly detection: {e}")
            
        return correlation_anomalies
    
    def comprehensive_anomaly_detection(self, df: pd.DataFrame) -> Dict:
        """Comprehensive anomaly detection using multiple methods with error handling"""
        results = {
            'statistical_anomalies': {},
            'machine_warnings': {},
            'correlation_anomalies': {},
            'downtime_events': [],
            'summary': {}
        }
        
        try:
            # Statistical anomalies for key metrics
            key_metrics = [
                'Stage1.Output.Measurement0.U.Actual',
                'Stage1.Output.Measurement1.U.Actual',
                'Stage2.Output.Measurement0.U.Actual',
                'Machine1.MaterialTemperature.U.Actual',
                'Machine1.MaterialPressure.U.Actual',
                'Machine2.MaterialTemperature.U.Actual',
                'Machine2.MaterialPressure.U.Actual'
            ]
            
            for metric in key_metrics:
                if metric in df.columns:
                    anomalies = self.detect_statistical_anomalies(df, metric)
                    if not anomalies.empty:
                        results['statistical_anomalies'][metric] = {
                            'count': len(anomalies),
                            'examples': anomalies[['time_stamp', metric]].head(5).to_dict('records'),
                            'z_score_threshold': self.anomaly_threshold
                        }
            
            # Machine failure patterns
            results['machine_warnings'] = self.detect_machine_failure_patterns(df)
            
            # Correlation anomalies
            results['correlation_anomalies'] = self.detect_machine_correlation_anomalies(df)
            
            # Production downtime
            results['downtime_events'] = self.detect_production_downtime(df)
            
            # Summary statistics
            total_statistical_anomalies = sum(len(data.get('examples', [])) 
                                           for data in results['statistical_anomalies'].values())
            total_machine_warnings = len(results['machine_warnings'])
            total_correlation_anomalies = len(results['correlation_anomalies'])
            total_downtime_events = len(results['downtime_events'])
            
            total_anomalies = (total_statistical_anomalies + total_machine_warnings + 
                             total_correlation_anomalies + total_downtime_events)
            
            # Determine overall risk level
            if total_anomalies == 0:
                risk_level = 'LOW'
            elif total_anomalies < 10:
                risk_level = 'MEDIUM'
            elif total_anomalies < 25:
                risk_level = 'HIGH'
            else:
                risk_level = 'CRITICAL'
            
            results['summary'] = {
                'total_statistical_anomalies': total_statistical_anomalies,
                'machine_warnings_count': total_machine_warnings,
                'correlation_anomalies_count': total_correlation_anomalies,
                'downtime_events_count': total_downtime_events,
                'total_anomalies': total_anomalies,
                'overall_risk_level': risk_level
            }
            
        except Exception as e:
            print(f"Error in comprehensive anomaly detection: {e}")
            results['error'] = str(e)
        
        return results
    
    def get_anomaly_summary(self, df: pd.DataFrame) -> Dict:
        """Get a quick summary of anomalies"""
        try:
            comprehensive_results = self.comprehensive_anomaly_detection(df)
            
            if 'error' in comprehensive_results:
                return {'error': comprehensive_results['error']}
                
            return {
                'risk_level': comprehensive_results['summary']['overall_risk_level'],
                'total_anomalies': comprehensive_results['summary']['total_anomalies'],
                'statistical_anomalies': comprehensive_results['summary']['total_statistical_anomalies'],
                'machine_warnings': comprehensive_results['summary']['machine_warnings_count'],
                'correlation_anomalies': comprehensive_results['summary']['correlation_anomalies_count'],
                'downtime_events': comprehensive_results['summary']['downtime_events_count']
            }
            
        except Exception as e:
            return {'error': f"Error generating anomaly summary: {e}"}