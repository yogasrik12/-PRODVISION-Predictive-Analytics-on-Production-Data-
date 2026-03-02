import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
import joblib
from typing import List, Dict, Optional

class AdvancedProductionPredictor:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            'gradient_boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'linear': LinearRegression()
        }
        self.scaler = StandardScaler()
        self.selected_model = None
        self.is_trained = False
        self.feature_columns = []
        self.best_model = None
        self.mae_score = None
        
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features for prediction"""
        df = df.copy()
        df['time_stamp'] = pd.to_datetime(df['time_stamp'])
        
        # Time-based features
        df['hour'] = df['time_stamp'].dt.hour
        df['day_of_week'] = df['time_stamp'].dt.dayofweek
        df['day_of_month'] = df['time_stamp'].dt.day
        df['week_of_year'] = df['time_stamp'].dt.isocalendar().week
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['month'] = df['time_stamp'].dt.month
        df['quarter'] = df['time_stamp'].dt.quarter
        
        # Rolling statistics for key metrics
        output_cols = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        for col in output_cols[:2]:  # Use first 2 output columns
            df[f'{col}_rolling_mean_4h'] = df[col].rolling(window=4, min_periods=1).mean()
            df[f'{col}_rolling_std_4h'] = df[col].rolling(window=4, min_periods=1).std()
            df[f'{col}_rolling_max_4h'] = df[col].rolling(window=4, min_periods=1).max()
        
        # Lag features
        main_output = 'Stage1.Output.Measurement0.U.Actual'
        if main_output in df.columns:
            for lag in [1, 2, 3, 6, 12]:
                df[f'output_lag_{lag}'] = df[main_output].shift(lag)
        
        # Machine performance ratios
        for machine in ['Machine1', 'Machine2', 'Machine3']:
            rpm_col = f'{machine}.MotorRPM.C.Actual'
            amp_col = f'{machine}.MotorAmperage.U.Actual'
            if rpm_col in df.columns and amp_col in df.columns:
                df[f'{machine}_efficiency'] = df[rpm_col] / (df[amp_col] + 1e-6)  # Avoid division by zero
        
        return df
    
    def select_features(self, df: pd.DataFrame) -> List[str]:
        """Select relevant features for modeling"""
        # Base time features
        base_features = [
            'hour', 'day_of_week', 'day_of_month', 'week_of_year', 
            'is_weekend', 'month', 'quarter'
        ]
        
        # Machine operational features
        machine_features = []
        for machine in ['Machine1', 'Machine2', 'Machine3']:
            machine_metrics = [
                f'{machine}.MotorAmperage.U.Actual',
                f'{machine}.MotorRPM.C.Actual', 
                f'{machine}.MaterialPressure.U.Actual',
                f'{machine}.MaterialTemperature.U.Actual',
                f'{machine}.Zone1Temperature.C.Actual',
                f'{machine}.Zone2Temperature.C.Actual',
                f'{machine}.ExitZoneTemperature.C.Actual'
            ]
            # Add efficiency if calculated
            if f'{machine}_efficiency' in df.columns:
                machine_metrics.append(f'{machine}_efficiency')
                
            machine_features.extend([col for col in machine_metrics if col in df.columns])
        
        # Output measurements
        output_features = [col for col in df.columns if 'Output' in col and 'Actual' in col]
        
        # Rolling features
        rolling_features = [col for col in df.columns if 'rolling' in col]
        
        # Lag features
        lag_features = [col for col in df.columns if 'lag' in col]
        
        # Combine all features
        all_features = (base_features + machine_features + output_features + 
                       rolling_features + lag_features)
        
        # Return only features that exist in dataframe
        available_features = [col for col in all_features if col in df.columns]
        
        return available_features
    
    def train(self, df: pd.DataFrame, target_column: str = 'Stage1.Output.Measurement0.U.Actual') -> bool:
        """Train multiple models and select the best one"""
        try:
            print("Starting model training...")
            
            # Create enhanced features
            df_enhanced = self.create_features(df)
            print(f"Enhanced dataframe shape: {df_enhanced.shape}")
            
            # Prepare target (next period)
            df_enhanced['target'] = df_enhanced[target_column].shift(-1)
            df_enhanced = df_enhanced.dropna(subset=['target'])
            print(f"Data after target preparation: {df_enhanced.shape}")
            
            # Select features
            self.feature_columns = self.select_features(df_enhanced)
            print(f"Selected {len(self.feature_columns)} features")
            
            if len(self.feature_columns) == 0:
                print("No features available for training")
                return False
            
            X = df_enhanced[self.feature_columns]
            y = df_enhanced['target']
            
            print(f"Training data shape - X: {X.shape}, y: {y.shape}")
            
            # Handle any remaining NaN values
            X = X.fillna(X.mean())
            y = y.fillna(y.mean())
            
            # Split data (time-series split)
            split_idx = int(0.8 * len(X))
            X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
            y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
            
            print(f"Train/test split: {X_train.shape}, {X_test.shape}")
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train and evaluate models
            best_score = float('inf')
            best_model_name = None
            model_performance = {}
            
            for name, model in self.models.items():
                print(f"Training {name}...")
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                
                mae = mean_absolute_error(y_test, y_pred)
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                
                model_performance[name] = {
                    'mae': mae,
                    'rmse': rmse,
                    'mse': mse
                }
                
                print(f"{name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}")
                
                if mae < best_score:
                    best_score = mae
                    best_model_name = name
                    self.selected_model = model
            
            self.is_trained = True
            self.best_model = best_model_name
            self.mae_score = best_score
            self.model_performance = model_performance
            
            print(f"Best model: {best_model_name} with MAE: {best_score:.4f}")
            return True
            
        except Exception as e:
            print(f"Training error: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    def predict(self, df: pd.DataFrame, periods: int = 7) -> Optional[List[float]]:
        """Generate future predictions"""
        if not self.is_trained:
            print("Model not trained yet")
            return None
            
        try:
            # Prepare the latest data point
            df_enhanced = self.create_features(df)
            latest_data = df_enhanced.iloc[[-1]][self.feature_columns]
            
            # Handle missing values in latest data
            latest_data = latest_data.fillna(latest_data.mean())
            
            latest_scaled = self.scaler.transform(latest_data)
            
            predictions = []
            current_features = latest_data.copy()
            
            for i in range(periods):
                # Predict next value
                pred = self.selected_model.predict(latest_scaled)[0]
                predictions.append(max(0, pred))  # Ensure non-negative prediction
                
                # For multi-step prediction, we would update features here
                # This is a simplified version - in production you'd update time features
                # and potentially use a recursive strategy
                
            return predictions
            
        except Exception as e:
            print(f"Prediction error: {str(e)}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_model_info(self) -> Dict:
        """Get information about the trained model"""
        if not self.is_trained:
            return {"status": "Not trained"}
        
        return {
            "status": "Trained",
            "best_model": self.best_model,
            "mae_score": self.mae_score,
            "feature_count": len(self.feature_columns),
            "model_performance": self.model_performance
        }
    
    def save_model(self, filepath: str):
        """Save trained model"""
        if self.is_trained:
            model_data = {
                'selected_model': self.selected_model,
                'scaler': self.scaler,
                'feature_columns': self.feature_columns,
                'best_model': self.best_model,
                'mae_score': self.mae_score
            }
            joblib.dump(model_data, filepath)
            print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load trained model"""
        try:
            model_data = joblib.load(filepath)
            self.selected_model = model_data['selected_model']
            self.scaler = model_data['scaler']
            self.feature_columns = model_data['feature_columns']
            self.best_model = model_data['best_model']
            self.mae_score = model_data['mae_score']
            self.is_trained = True
            print(f"Model loaded from {filepath}")
        except Exception as e:
            print(f"Error loading model: {str(e)}")