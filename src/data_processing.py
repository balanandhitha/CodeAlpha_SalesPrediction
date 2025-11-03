"""
Data Processing Module for Sales Prediction
Handles data loading, cleaning, transformation, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


class DataProcessor:
    """Class to handle all data processing tasks"""
    
    def __init__(self, filepath):
        """
        Initialize DataProcessor
        
        Args:
            filepath (str): Path to the CSV file
        """
        self.filepath = filepath
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
    def load_data(self):
        """Load data from CSV file"""
        if not os.path.exists(self.filepath):
            raise FileNotFoundError(f"Dataset not found at {self.filepath}")
        
        self.data = pd.read_csv(self.filepath)
        print(f"✓ Data loaded successfully: {self.data.shape[0]} rows, {self.data.shape[1]} columns")
        return self.data
    
    def explore_data(self):
        """Perform basic exploratory data analysis"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        
        print("\n📊 Dataset Info:")
        print(f"   Shape: {self.data.shape}")
        print(f"   Columns: {list(self.data.columns)}")
        
        print("\n📈 Statistical Summary:")
        print(self.data.describe())
        
        print("\n🔍 Missing Values:")
        missing = self.data.isnull().sum()
        if missing.sum() == 0:
            print("   No missing values found! ✓")
        else:
            print(missing[missing > 0])
        
        print("\n📉 Data Types:")
        print(self.data.dtypes)
        
        print("\n🎯 Target Variable (Sales) Distribution:")
        print(f"   Mean: ${self.data['Sales'].mean():.2f}K")
        print(f"   Median: ${self.data['Sales'].median():.2f}K")
        print(f"   Std Dev: ${self.data['Sales'].std():.2f}K")
        print(f"   Min: ${self.data['Sales'].min():.2f}K")
        print(f"   Max: ${self.data['Sales'].max():.2f}K")
        
        return self.data.describe()
    
    def clean_data(self):
        """Clean the dataset"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("\n" + "="*60)
        print("DATA CLEANING")
        print("="*60)
        
        initial_rows = len(self.data)
        
        # Remove duplicates
        self.data = self.data.drop_duplicates()
        duplicates_removed = initial_rows - len(self.data)
        print(f"✓ Duplicates removed: {duplicates_removed}")
        
        # Handle missing values
        missing_before = self.data.isnull().sum().sum()
        self.data = self.data.dropna()
        missing_after = self.data.isnull().sum().sum()
        print(f"✓ Missing values handled: {missing_before} → {missing_after}")
        
        # Remove outliers using IQR method
        Q1 = self.data.quantile(0.25)
        Q3 = self.data.quantile(0.75)
        IQR = Q3 - Q1
        
        outliers_mask = ~((self.data < (Q1 - 1.5 * IQR)) | (self.data > (Q3 + 1.5 * IQR))).any(axis=1)
        outliers_removed = len(self.data) - outliers_mask.sum()
        self.data = self.data[outliers_mask]
        
        print(f"✓ Outliers removed: {outliers_removed}")
        print(f"✓ Final dataset size: {len(self.data)} rows")
        
        return self.data
    
    def engineer_features(self):
        """Create new features from existing ones"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        # Total advertising spend
        self.data['Total_Spend'] = self.data['TV'] + self.data['Radio'] + self.data['Newspaper']
        print("✓ Created: Total_Spend (sum of all advertising)")
        
        # Advertising ratios
        self.data['TV_Ratio'] = self.data['TV'] / (self.data['Total_Spend'] + 1e-5)
        self.data['Radio_Ratio'] = self.data['Radio'] / (self.data['Total_Spend'] + 1e-5)
        self.data['Newspaper_Ratio'] = self.data['Newspaper'] / (self.data['Total_Spend'] + 1e-5)
        print("✓ Created: TV_Ratio, Radio_Ratio, Newspaper_Ratio")
        
        # Interaction features
        self.data['TV_Radio_Interaction'] = self.data['TV'] * self.data['Radio']
        self.data['TV_Newspaper_Interaction'] = self.data['TV'] * self.data['Newspaper']
        print("✓ Created: Interaction features between channels")
        
        # Polynomial features for key predictors
        self.data['TV_Squared'] = self.data['TV'] ** 2
        self.data['Radio_Squared'] = self.data['Radio'] ** 2
        print("✓ Created: Polynomial features (squared terms)")
        
        print(f"\n✓ Total features: {len(self.data.columns) - 1} (excluding target 'Sales')")
        
        return self.data
    
    def prepare_train_test_split(self, test_size=0.2, random_state=42):
        """
        Split data into training and testing sets
        
        Args:
            test_size (float): Proportion of data for testing
            random_state (int): Random seed for reproducibility
        """
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        print("\n" + "="*60)
        print("TRAIN-TEST SPLIT")
        print("="*60)
        
        # Separate features and target
        X = self.data.drop('Sales', axis=1)
        y = self.data['Sales']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        print(f"✓ Training set: {len(self.X_train)} samples ({(1-test_size)*100:.0f}%)")
        print(f"✓ Testing set: {len(self.X_test)} samples ({test_size*100:.0f}%)")
        print(f"✓ Features: {len(X.columns)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def scale_features(self):
        """Scale features using StandardScaler"""
        if self.X_train is None:
            raise ValueError("Data not split. Call prepare_train_test_split() first.")
        
        print("\n" + "="*60)
        print("FEATURE SCALING")
        print("="*60)
        
        # Fit scaler on training data and transform both sets
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Convert back to DataFrame for easier handling
        self.X_train_scaled = pd.DataFrame(
            self.X_train_scaled, 
            columns=self.X_train.columns,
            index=self.X_train.index
        )
        self.X_test_scaled = pd.DataFrame(
            self.X_test_scaled, 
            columns=self.X_test.columns,
            index=self.X_test.index
        )
        
        print("✓ Features scaled using StandardScaler")
        print("✓ Mean ≈ 0, Standard Deviation ≈ 1")
        
        return self.X_train_scaled, self.X_test_scaled
    
    def get_feature_importance_data(self):
        """Return feature names for importance analysis"""
        if self.X_train is None:
            raise ValueError("Data not split. Call prepare_train_test_split() first.")
        
        return list(self.X_train.columns)
    
    def get_correlation_matrix(self):
        """Calculate and return correlation matrix"""
        if self.data is None:
            raise ValueError("Data not loaded. Call load_data() first.")
        
        return self.data.corr()


def process_data_pipeline(filepath, use_scaling=True, engineer_features_flag=True):
    """
    Complete data processing pipeline
    
    Args:
        filepath (str): Path to CSV file
        use_scaling (bool): Whether to scale features
        engineer_features_flag (bool): Whether to engineer new features
    
    Returns:
        tuple: Processed data ready for modeling
    """
    processor = DataProcessor(filepath)
    
    # Load and explore
    processor.load_data()
    processor.explore_data()
    
    # Clean data
    processor.clean_data()
    
    # Engineer features if requested
    if engineer_features_flag:
        processor.engineer_features()
    
    # Split data
    processor.prepare_train_test_split()
    
    # Scale features if requested
    if use_scaling:
        X_train, X_test = processor.scale_features()
    else:
        X_train, X_test = processor.X_train, processor.X_test
    
    y_train, y_test = processor.y_train, processor.y_test
    
    return X_train, X_test, y_train, y_test, processor


if __name__ == "__main__":
    # Test the data processor
    filepath = "../advertising.csv"
    X_train, X_test, y_train, y_test, processor = process_data_pipeline(filepath)
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY! ✓")
    print("="*60)
    print(f"\nReady for modeling with {X_train.shape[1]} features")
