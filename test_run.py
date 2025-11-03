"""
Quick Test Script for Sales Prediction
Validates the setup and runs a simple prediction
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def test_imports():
    """Test if all modules can be imported"""
    print("🔄 Testing imports...")
    
    try:
        from data_processing import DataProcessor
        print("   ✓ data_processing module")
    except Exception as e:
        print(f"   ❌ data_processing module: {e}")
        return False
    
    try:
        from modeling import SalesPredictionModel
        print("   ✓ modeling module")
    except Exception as e:
        print(f"   ❌ modeling module: {e}")
        return False
    
    try:
        import numpy
        print("   ✓ numpy")
    except Exception as e:
        print(f"   ❌ numpy: {e}")
        return False
    
    try:
        import pandas
        print("   ✓ pandas")
    except Exception as e:
        print(f"   ❌ pandas: {e}")
        return False
    
    try:
        import sklearn
        print("   ✓ scikit-learn")
    except Exception as e:
        print(f"   ❌ scikit-learn: {e}")
        return False
    
    return True


def test_data_loading():
    """Test data loading"""
    print("\n🔄 Testing data loading...")
    
    try:
        from data_processing import DataProcessor
        
        processor = DataProcessor("advertising.csv")
        data = processor.load_data()
        
        print(f"   ✓ Data loaded: {data.shape[0]} rows, {data.shape[1]} columns")
        print(f"   ✓ Columns: {list(data.columns)}")
        
        return True
    except Exception as e:
        print(f"   ❌ Data loading failed: {e}")
        return False


def test_simple_prediction():
    """Test a simple prediction"""
    print("\n🔄 Testing simple prediction...")
    
    try:
        from data_processing import DataProcessor
        from modeling import SalesPredictionModel
        from sklearn.model_selection import train_test_split
        
        # Load data
        processor = DataProcessor("advertising.csv")
        data = processor.load_data()
        
        # Simple split without feature engineering
        X = data[['TV', 'Radio', 'Newspaper']]
        y = data['Sales']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Train a simple model
        model_trainer = SalesPredictionModel()
        model_trainer.initialize_models()
        
        # Train just Linear Regression
        from sklearn.linear_model import LinearRegression
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = lr_model.predict(X_test)
        
        # Calculate R² score
        from sklearn.metrics import r2_score
        r2 = r2_score(y_test, y_pred)
        
        print(f"   ✓ Model trained successfully")
        print(f"   ✓ R² Score: {r2:.4f}")
        
        # Test prediction with sample data
        sample = [[200.0, 30.0, 40.0]]  # TV, Radio, Newspaper
        prediction = lr_model.predict(sample)
        
        print(f"\n   📊 Sample Prediction:")
        print(f"      Input: TV=$200K, Radio=$30K, Newspaper=$40K")
        print(f"      Predicted Sales: ${prediction[0]:.2f}K")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Prediction test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "="*60)
    print(" "*15 + "SALES PREDICTION - QUICK TEST")
    print("="*60 + "\n")
    
    tests_passed = 0
    total_tests = 3
    
    # Test 1: Imports
    if test_imports():
        tests_passed += 1
    
    # Test 2: Data Loading
    if test_data_loading():
        tests_passed += 1
    
    # Test 3: Simple Prediction
    if test_simple_prediction():
        tests_passed += 1
    
    # Summary
    print("\n" + "="*60)
    print(f"TESTS COMPLETED: {tests_passed}/{total_tests} passed")
    print("="*60)
    
    if tests_passed == total_tests:
        print("\n✓ All tests passed! System is ready.")
        print("\n📝 Next steps:")
        print("   1. Run 'python train.py' for full model training")
        print("   2. Run 'python analyze.py' for analysis and visualizations")
        return 0
    else:
        print(f"\n⚠️ {total_tests - tests_passed} test(s) failed. Please check the errors above.")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
