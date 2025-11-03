"""
Modeling Module for Sales Prediction
Implements multiple regression models and evaluation metrics
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score
import joblib
import os


class SalesPredictionModel:
    """Class for building and evaluating sales prediction models"""
    
    def __init__(self):
        """Initialize the model"""
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = -np.inf
        
    def initialize_models(self):
        """Initialize multiple regression models"""
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0, random_state=42),
            'Lasso Regression': Lasso(alpha=0.1, random_state=42),
            'ElasticNet': ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42),
            'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=42),
            'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
        }
        print(f"✓ Initialized {len(self.models)} models")
        return self.models
    
    def train_model(self, model_name, X_train, y_train):
        """
        Train a specific model
        
        Args:
            model_name (str): Name of the model to train
            X_train: Training features
            y_train: Training target
        """
        if model_name not in self.models:
            raise ValueError(f"Model {model_name} not found")
        
        model = self.models[model_name]
        model.fit(X_train, y_train)
        return model
    
    def evaluate_model(self, model, X_test, y_test, model_name="Model"):
        """
        Evaluate a trained model
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name (str): Name of the model
        
        Returns:
            dict: Evaluation metrics
        """
        y_pred = model.predict(X_test)
        
        metrics = {
            'Model': model_name,
            'R² Score': r2_score(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'MAE': mean_absolute_error(y_test, y_pred),
            'MAPE': np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        }
        
        return metrics, y_pred
    
    def train_all_models(self, X_train, y_train, X_test, y_test):
        """
        Train and evaluate all models
        
        Args:
            X_train: Training features
            y_train: Training target
            X_test: Test features
            y_test: Test target
        
        Returns:
            DataFrame: Results for all models
        """
        print("\n" + "="*60)
        print("TRAINING MODELS")
        print("="*60)
        
        if not self.models:
            self.initialize_models()
        
        results_list = []
        
        for name, model in self.models.items():
            print(f"\n🔄 Training {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Evaluate on test set
            metrics, y_pred = self.evaluate_model(model, X_test, y_test, name)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, 
                                       scoring='r2', n_jobs=-1)
            metrics['CV Mean R²'] = cv_scores.mean()
            metrics['CV Std R²'] = cv_scores.std()
            
            results_list.append(metrics)
            
            # Track best model
            if metrics['R² Score'] > self.best_score:
                self.best_score = metrics['R² Score']
                self.best_model = model
                self.best_model_name = name
            
            print(f"   ✓ R² Score: {metrics['R² Score']:.4f}")
            print(f"   ✓ RMSE: {metrics['RMSE']:.4f}")
            print(f"   ✓ MAE: {metrics['MAE']:.4f}")
        
        self.results = pd.DataFrame(results_list)
        self.results = self.results.sort_values('R² Score', ascending=False)
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(self.results.to_string(index=False))
        
        print("\n" + "="*60)
        print(f"🏆 BEST MODEL: {self.best_model_name}")
        print(f"   R² Score: {self.best_score:.4f}")
        print("="*60)
        
        return self.results
    
    def get_feature_importance(self, feature_names):
        """
        Get feature importance from the best model
        
        Args:
            feature_names (list): List of feature names
        
        Returns:
            DataFrame: Feature importance
        """
        if self.best_model is None:
            raise ValueError("No model trained yet")
        
        # Check if model supports feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            importance = self.best_model.feature_importances_
        elif hasattr(self.best_model, 'coef_'):
            importance = np.abs(self.best_model.coef_)
        else:
            print("⚠️ Model doesn't support feature importance extraction")
            return None
        
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False)
        
        return feature_importance
    
    def predict(self, X):
        """
        Make predictions using the best model
        
        Args:
            X: Features to predict on
        
        Returns:
            array: Predictions
        """
        if self.best_model is None:
            raise ValueError("No model trained yet")
        
        return self.best_model.predict(X)
    
    def save_model(self, filepath='models/best_model.pkl'):
        """
        Save the best model to disk
        
        Args:
            filepath (str): Path to save the model
        """
        if self.best_model is None:
            raise ValueError("No model trained yet")
        
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Save model
        joblib.dump({
            'model': self.best_model,
            'model_name': self.best_model_name,
            'score': self.best_score
        }, filepath)
        
        print(f"\n✓ Model saved to {filepath}")
    
    def load_model(self, filepath='models/best_model.pkl'):
        """
        Load a model from disk
        
        Args:
            filepath (str): Path to load the model from
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found at {filepath}")
        
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.best_score = model_data['score']
        
        print(f"✓ Model loaded from {filepath}")
        print(f"  Model: {self.best_model_name}")
        print(f"  R² Score: {self.best_score:.4f}")
    
    def analyze_advertising_impact(self, X_train, y_train, feature_names):
        """
        Analyze how changes in advertising impact sales
        
        Args:
            X_train: Training features
            y_train: Training target
            feature_names (list): List of feature names
        
        Returns:
            DataFrame: Impact analysis
        """
        print("\n" + "="*60)
        print("ADVERTISING IMPACT ANALYSIS")
        print("="*60)
        
        # Train a simple linear regression for interpretability
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        
        # Get coefficients for original features only
        original_features = ['TV', 'Radio', 'Newspaper']
        impact_data = []
        
        for feature in original_features:
            if feature in feature_names:
                idx = feature_names.index(feature)
                coef = lr_model.coef_[idx]
                impact_data.append({
                    'Channel': feature,
                    'Coefficient': coef,
                    'Impact': f"${coef:.4f}K increase in sales per $1K spent",
                    'Relative Importance': abs(coef)
                })
        
        impact_df = pd.DataFrame(impact_data)
        impact_df = impact_df.sort_values('Relative Importance', ascending=False)
        
        print("\n📊 Advertising Channel Impact:")
        for _, row in impact_df.iterrows():
            print(f"\n   {row['Channel']}:")
            print(f"      Coefficient: {row['Coefficient']:.4f}")
            print(f"      {row['Impact']}")
        
        # Calculate ROI
        print("\n💰 Return on Investment (ROI) Ranking:")
        for i, (_, row) in enumerate(impact_df.iterrows(), 1):
            print(f"   {i}. {row['Channel']}: {row['Coefficient']:.4f}x return")
        
        return impact_df
    
    def predict_sales_scenarios(self, base_spending, scaler=None):
        """
        Predict sales for different spending scenarios
        
        Args:
            base_spending (dict): Base spending amounts
            scaler: Scaler object if features need to be scaled
        
        Returns:
            DataFrame: Scenario predictions
        """
        if self.best_model is None:
            raise ValueError("No model trained yet")
        
        scenarios = {
            'Current Spending': base_spending,
            'Increase TV by 20%': {**base_spending, 'TV': base_spending['TV'] * 1.2},
            'Increase Radio by 20%': {**base_spending, 'Radio': base_spending['Radio'] * 1.2},
            'Increase Newspaper by 20%': {**base_spending, 'Newspaper': base_spending['Newspaper'] * 1.2},
            'Increase All by 10%': {
                'TV': base_spending['TV'] * 1.1,
                'Radio': base_spending['Radio'] * 1.1,
                'Newspaper': base_spending['Newspaper'] * 1.1
            },
            'Decrease All by 10%': {
                'TV': base_spending['TV'] * 0.9,
                'Radio': base_spending['Radio'] * 0.9,
                'Newspaper': base_spending['Newspaper'] * 0.9
            }
        }
        
        results = []
        
        for scenario_name, spending in scenarios.items():
            # Create feature vector (simplified - just base features)
            X_scenario = pd.DataFrame([spending])
            
            # Add engineered features if needed
            if 'Total_Spend' in self.best_model.feature_names_in_ if hasattr(self.best_model, 'feature_names_in_') else []:
                X_scenario['Total_Spend'] = X_scenario['TV'] + X_scenario['Radio'] + X_scenario['Newspaper']
                X_scenario['TV_Ratio'] = X_scenario['TV'] / (X_scenario['Total_Spend'] + 1e-5)
                X_scenario['Radio_Ratio'] = X_scenario['Radio'] / (X_scenario['Total_Spend'] + 1e-5)
                X_scenario['Newspaper_Ratio'] = X_scenario['Newspaper'] / (X_scenario['Total_Spend'] + 1e-5)
                X_scenario['TV_Radio_Interaction'] = X_scenario['TV'] * X_scenario['Radio']
                X_scenario['TV_Newspaper_Interaction'] = X_scenario['TV'] * X_scenario['Newspaper']
                X_scenario['TV_Squared'] = X_scenario['TV'] ** 2
                X_scenario['Radio_Squared'] = X_scenario['Radio'] ** 2
            
            # Scale if needed
            if scaler is not None:
                X_scenario = scaler.transform(X_scenario)
            
            prediction = self.predict(X_scenario)[0]
            total_spend = sum(spending.values())
            
            results.append({
                'Scenario': scenario_name,
                'TV': spending['TV'],
                'Radio': spending['Radio'],
                'Newspaper': spending['Newspaper'],
                'Total Spend': total_spend,
                'Predicted Sales': prediction,
                'ROI': (prediction / total_spend) if total_spend > 0 else 0
            })
        
        return pd.DataFrame(results)


if __name__ == "__main__":
    print("Sales Prediction Modeling Module")
    print("Use this module with train.py for complete training pipeline")
