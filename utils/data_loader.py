import pandas as pd
import numpy as np
from typing import Optional, Dict, List
import io

class DataLoader:
    def __init__(self):
        self.data = None
        self.file_path = None
        
    def load_csv(self, file_object) -> Optional[pd.DataFrame]:
        """Load data from CSV file or UploadedFile object with robust error handling"""
        try:
            print(f"Loading data from {type(file_object)}...")
            
            # Handle both file paths and Streamlit UploadedFile objects
            if hasattr(file_object, 'read'):  # It's a file-like object (UploadedFile)
                self.data = pd.read_csv(file_object)
                print("Data loaded from file-like object")
            else:  # It's a file path string
                self.data = pd.read_csv(file_object)
                print(f"Data loaded from file path: {file_object}")
            
            # Basic data validation
            self._validate_data()
            
            # Preprocess data
            self._preprocess_data()
            
            print(f"Data loaded successfully: {self.data.shape}")
            return self.data
            
        except Exception as e:
            print(f"Error loading data: {str(e)}")
            return None
    
    def _validate_data(self):
        """Validate the loaded data"""
        if self.data is None:
            raise ValueError("No data loaded")
        
        # Check for required columns
        if 'time_stamp' not in self.data.columns:
            # Try to find timestamp column with different names
            timestamp_variants = ['timestamp', 'time', 'date', 'DateTime']
            found_timestamp = False
            
            for variant in timestamp_variants:
                if variant in self.data.columns:
                    self.data.rename(columns={variant: 'time_stamp'}, inplace=True)
                    found_timestamp = True
                    print(f"Renamed column '{variant}' to 'time_stamp'")
                    break
            
            if not found_timestamp:
                raise ValueError("Required timestamp column not found in data. Available columns: " + str(self.data.columns.tolist()))
        
        # Check for sufficient data
        if len(self.data) < 10:
            raise ValueError(f"Insufficient data points for analysis. Only {len(self.data)} rows found.")
        
        print(f"Data validation passed: {len(self.data)} rows, {len(self.data.columns)} columns")
    
    def _preprocess_data(self):
        """Preprocess the loaded data"""
        # Convert timestamp to datetime
        try:
            self.data['time_stamp'] = pd.to_datetime(self.data['time_stamp'])
            print("Timestamp conversion successful")
        except Exception as e:
            print(f"Error converting timestamp: {e}")
            # Try to infer datetime format
            self.data['time_stamp'] = pd.to_datetime(self.data['time_stamp'], infer_datetime_format=True)
        
        # Sort by timestamp
        self.data = self.data.sort_values('time_stamp').reset_index(drop=True)
        print("Data sorted by timestamp")
        
        # Handle missing values
        self._handle_missing_values()
        
        # Remove duplicate timestamps
        initial_count = len(self.data)
        self.data = self.data.drop_duplicates(subset=['time_stamp'], keep='last')
        removed_count = initial_count - len(self.data)
        if removed_count > 0:
            print(f"Removed {removed_count} duplicate timestamps")
        
        print(f"Final data shape after preprocessing: {self.data.shape}")
    
    def _handle_missing_values(self):
        """Handle missing values in the dataset"""
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        
        missing_before = self.data[numeric_cols].isna().sum().sum()
        if missing_before > 0:
            print(f"Found {missing_before} missing values in numeric columns")
        
        for col in numeric_cols:
            # Forward fill
            self.data[col] = self.data[col].fillna(method='ffill')
            # Backward fill for any remaining NaNs at the beginning
            self.data[col] = self.data[col].fillna(method='bfill')
            # If still NaN, fill with mean
            if self.data[col].isna().any():
                col_mean = self.data[col].mean()
                self.data[col] = self.data[col].fillna(col_mean)
                print(f"Filled remaining NaN values in {col} with mean: {col_mean:.2f}")
        
        missing_after = self.data[numeric_cols].isna().sum().sum()
        if missing_after == 0:
            print("All missing values handled successfully")
        else:
            print(f"Warning: {missing_after} missing values remain after processing")
    
    def get_data_info(self) -> Dict:
        """Get information about the loaded data"""
        if self.data is None:
            return {"status": "No data loaded"}
        
        info = {
            "status": "Loaded successfully",
            "shape": self.data.shape,
            "columns": len(self.data.columns),
            "time_range": {
                "start": self.data['time_stamp'].min().strftime('%Y-%m-%d %H:%M:%S'),
                "end": self.data['time_stamp'].max().strftime('%Y-%m-%d %H:%M:%S')
            },
            "duration_days": (self.data['time_stamp'].max() - self.data['time_stamp'].min()).days,
            "numeric_columns": len(self.data.select_dtypes(include=[np.number]).columns),
            "categorical_columns": len(self.data.select_dtypes(include=['object']).columns),
            "missing_values": self.data.isnull().sum().sum()
        }
        
        return info
    
    def get_column_categories(self) -> Dict[str, List[str]]:
        """Categorize columns by type"""
        if self.data is None:
            return {}
        
        # Get all column names
        all_columns = self.data.columns.tolist()
        
        categories = {
            'timestamp': ['time_stamp'],
            'output_metrics': [col for col in all_columns if 'Output' in col],
            'machine_metrics': [col for col in all_columns if any(machine in col for machine in ['Machine1', 'Machine2', 'Machine3'])],
            'temperature_metrics': [col for col in all_columns if 'Temperature' in col],
            'pressure_metrics': [col for col in all_columns if 'Pressure' in col],
            'motor_metrics': [col for col in all_columns if 'Motor' in col],
            'ambient_conditions': [col for col in all_columns if 'Ambient' in col],
            'raw_material': [col for col in all_columns if 'RawMaterial' in col or 'Property' in col],
            'other_metrics': [col for col in all_columns if col not in ['time_stamp'] and 
                            not any(keyword in col for keyword in ['Output', 'Machine', 'Temperature', 
                                                                  'Pressure', 'Motor', 'Ambient', 'RawMaterial', 'Property'])]
        }
        
        # Remove empty categories
        categories = {k: v for k, v in categories.items() if v}
        
        print(f"Column categories: { {k: len(v) for k, v in categories.items()} }")
        return categories
    
    def filter_by_date_range(self, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Filter data by date range"""
        if self.data is None:
            return None
        
        try:
            start_dt = pd.to_datetime(start_date)
            end_dt = pd.to_datetime(end_date)
            
            filtered_data = self.data[
                (self.data['time_stamp'] >= start_dt) & 
                (self.data['time_stamp'] <= end_dt)
            ]
            
            print(f"Filtered data from {len(self.data)} to {len(filtered_data)} rows")
            return filtered_data
            
        except Exception as e:
            print(f"Error filtering data: {str(e)}")
            return None
    
    def get_sample_data(self, n_samples: int = 5) -> pd.DataFrame:
        """Get sample data for preview"""
        if self.data is None:
            return pd.DataFrame()
        
        return self.data.head(n_samples)
    
    def get_column_stats(self) -> Dict:
        """Get basic statistics for numeric columns"""
        if self.data is None:
            return {}
        
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        stats = {}
        
        for col in numeric_cols[:10]:  # Limit to first 10 columns for performance
            stats[col] = {
                'mean': float(self.data[col].mean()),
                'std': float(self.data[col].std()),
                'min': float(self.data[col].min()),
                'max': float(self.data[col].max()),
                'missing': int(self.data[col].isna().sum())
            }
        
        return stats