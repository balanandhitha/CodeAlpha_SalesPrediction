"""
Main Training Script for Sales Prediction
Complete pipeline from data loading to model training and evaluation
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing import process_data_pipeline
from modeling import SalesPredictionModel
import warnings
warnings.filterwarnings('ignore')


def main():
    """Main training pipeline"""
    
    print("\n" + "="*70)
    print(" "*15 + "SALES PREDICTION MODEL TRAINING")
    print("="*70)
    
    # Configuration
    DATA_PATH = "advertising.csv"
    MODEL_SAVE_PATH = "models/sales_prediction_model.pkl"
    
    # Step 1: Data Processing
    print("\n🔄 STEP 1: DATA PROCESSING")
    print("-" * 70)
    
    X_train, X_test, y_train, y_test, processor = process_data_pipeline(
        filepath=DATA_PATH,
        use_scaling=True,
        engineer_features_flag=True
    )
    
    # Step 2: Model Training
    print("\n🔄 STEP 2: MODEL TRAINING & EVALUATION")
    print("-" * 70)
    
    model_trainer = SalesPredictionModel()
    model_trainer.initialize_models()
    results = model_trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Step 3: Feature Importance Analysis
    print("\n🔄 STEP 3: FEATURE IMPORTANCE ANALYSIS")
    print("-" * 70)
    
    feature_names = processor.get_feature_importance_data()
    feature_importance = model_trainer.get_feature_importance(feature_names)
    
    if feature_importance is not None:
        print("\n📊 Top 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
    
    # Step 4: Advertising Impact Analysis
    print("\n🔄 STEP 4: ADVERTISING IMPACT ANALYSIS")
    print("-" * 70)
    
    impact_analysis = model_trainer.analyze_advertising_impact(
        X_train, y_train, feature_names
    )
    
    # Step 5: Scenario Predictions
    print("\n🔄 STEP 5: SALES PREDICTION SCENARIOS")
    print("-" * 70)
    
    # Use median spending as base scenario
    base_spending = {
        'TV': processor.data['TV'].median(),
        'Radio': processor.data['Radio'].median(),
        'Newspaper': processor.data['Newspaper'].median()
    }
    
    print(f"\n📍 Base Spending Scenario:")
    print(f"   TV: ${base_spending['TV']:.2f}K")
    print(f"   Radio: ${base_spending['Radio']:.2f}K")
    print(f"   Newspaper: ${base_spending['Newspaper']:.2f}K")
    
    # Note: Scenario predictions simplified for now
    print("\n💡 Scenario Analysis:")
    print("   Run analyze.py for detailed scenario predictions and visualizations")
    
    # Step 6: Save Model
    print("\n🔄 STEP 6: SAVING MODEL")
    print("-" * 70)
    
    model_trainer.save_model(MODEL_SAVE_PATH)
    
    # Final Summary
    print("\n" + "="*70)
    print(" "*20 + "TRAINING COMPLETED! ✓")
    print("="*70)
    
    print("\n📈 FINAL RESULTS:")
    print(f"   Best Model: {model_trainer.best_model_name}")
    print(f"   R² Score: {model_trainer.best_score:.4f}")
    print(f"   Model saved to: {MODEL_SAVE_PATH}")
    
    print("\n🎯 KEY INSIGHTS:")
    if impact_analysis is not None and len(impact_analysis) > 0:
        top_channel = impact_analysis.iloc[0]
        print(f"   • Most Effective Channel: {top_channel['Channel']}")
        print(f"   • Expected Return: ${top_channel['Coefficient']:.4f}K per $1K spent")
    
    print("\n📊 NEXT STEPS:")
    print("   1. Run 'python analyze.py' for detailed analysis and visualizations")
    print("   2. Check 'models/' folder for saved model")
    print("   3. Use the model for predictions on new data")
    
    print("\n" + "="*70 + "\n")
    
    return model_trainer, processor, results


if __name__ == "__main__":
    try:
        model_trainer, processor, results = main()
        print("✓ Training pipeline completed successfully!")
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
