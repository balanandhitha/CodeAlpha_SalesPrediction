"""
Analysis and Visualization Script for Sales Prediction
Generates comprehensive analysis, visualizations, and insights
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_processing import process_data_pipeline
from modeling import SalesPredictionModel
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


def setup_plot_style():
    """Setup matplotlib style"""
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette("husl")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10


def plot_correlation_matrix(data, save_path='outputs/correlation_matrix.png'):
    """Plot correlation matrix"""
    plt.figure(figsize=(12, 10))
    
    # Select only original features and target
    features = ['TV', 'Radio', 'Newspaper', 'Sales']
    corr_data = data[features].corr()
    
    sns.heatmap(corr_data, annot=True, fmt='.3f', cmap='coolwarm', 
                center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    
    plt.title('Correlation Matrix: Advertising Channels vs Sales', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Correlation matrix saved to {save_path}")
    plt.close()


def plot_feature_distributions(data, save_path='outputs/feature_distributions.png'):
    """Plot distributions of features"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    features = ['TV', 'Radio', 'Newspaper', 'Sales']
    
    for idx, feature in enumerate(features):
        ax = axes[idx // 2, idx % 2]
        
        # Histogram with KDE
        ax.hist(data[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
        ax2 = ax.twinx()
        data[feature].plot(kind='kde', ax=ax2, color='red', linewidth=2)
        ax2.set_ylabel('Density', fontsize=10)
        
        ax.set_xlabel(f'{feature} ($K)', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)
        ax.set_title(f'Distribution of {feature}', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        
        # Add statistics
        mean_val = data[feature].mean()
        median_val = data[feature].median()
        ax.axvline(mean_val, color='green', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
        ax.axvline(median_val, color='orange', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
        ax.legend()
    
    plt.suptitle('Feature Distributions Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature distributions saved to {save_path}")
    plt.close()


def plot_scatter_relationships(data, save_path='outputs/scatter_relationships.png'):
    """Plot scatter plots showing relationships"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    channels = ['TV', 'Radio', 'Newspaper']
    colors = ['blue', 'green', 'red']
    
    for idx, (channel, color) in enumerate(zip(channels, colors)):
        ax = axes[idx]
        
        # Scatter plot
        ax.scatter(data[channel], data['Sales'], alpha=0.6, color=color, edgecolor='black', s=50)
        
        # Add regression line
        z = np.polyfit(data[channel], data['Sales'], 1)
        p = np.poly1d(z)
        ax.plot(data[channel], p(data[channel]), "r--", linewidth=2, label=f'Trend: y={z[0]:.3f}x+{z[1]:.3f}')
        
        # Calculate correlation
        corr = data[channel].corr(data['Sales'])
        
        ax.set_xlabel(f'{channel} Spending ($K)', fontsize=11)
        ax.set_ylabel('Sales ($K)', fontsize=11)
        ax.set_title(f'{channel} vs Sales\nCorrelation: {corr:.3f}', fontsize=12, fontweight='bold')
        ax.grid(alpha=0.3)
        ax.legend()
    
    plt.suptitle('Advertising Channels vs Sales Relationships', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Scatter relationships saved to {save_path}")
    plt.close()


def plot_model_comparison(results, save_path='outputs/model_comparison.png'):
    """Plot model comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Sort by R² Score
    results_sorted = results.sort_values('R² Score', ascending=True)
    
    # R² Score comparison
    ax1 = axes[0]
    bars1 = ax1.barh(results_sorted['Model'], results_sorted['R² Score'], color='steelblue', edgecolor='black')
    ax1.set_xlabel('R² Score', fontsize=11, fontweight='bold')
    ax1.set_title('Model Performance: R² Score', fontsize=12, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for bar in bars1:
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    # RMSE comparison
    ax2 = axes[1]
    results_sorted_rmse = results.sort_values('RMSE', ascending=False)
    bars2 = ax2.barh(results_sorted_rmse['Model'], results_sorted_rmse['RMSE'], color='coral', edgecolor='black')
    ax2.set_xlabel('RMSE (Lower is Better)', fontsize=11, fontweight='bold')
    ax2.set_title('Model Performance: RMSE', fontsize=12, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for bar in bars2:
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2, f'{width:.4f}', 
                ha='left', va='center', fontsize=9, fontweight='bold')
    
    plt.suptitle('Model Comparison Dashboard', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Model comparison saved to {save_path}")
    plt.close()


def plot_predictions_vs_actual(model, X_test, y_test, save_path='outputs/predictions_vs_actual.png'):
    """Plot predictions vs actual values"""
    y_pred = model.predict(X_test)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Scatter plot
    ax1 = axes[0]
    ax1.scatter(y_test, y_pred, alpha=0.6, color='blue', edgecolor='black', s=50)
    
    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
    
    ax1.set_xlabel('Actual Sales ($K)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Predicted Sales ($K)', fontsize=11, fontweight='bold')
    ax1.set_title('Predicted vs Actual Sales', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Calculate metrics
    from sklearn.metrics import r2_score, mean_squared_error
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    ax1.text(0.05, 0.95, f'R² = {r2:.4f}\nRMSE = {rmse:.4f}', 
            transform=ax1.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Residuals plot
    ax2 = axes[1]
    residuals = y_test - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, color='green', edgecolor='black', s=50)
    ax2.axhline(y=0, color='r', linestyle='--', linewidth=2)
    
    ax2.set_xlabel('Predicted Sales ($K)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Residuals ($K)', fontsize=11, fontweight='bold')
    ax2.set_title('Residual Plot', fontsize=12, fontweight='bold')
    ax2.grid(alpha=0.3)
    
    plt.suptitle('Prediction Quality Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Predictions vs actual saved to {save_path}")
    plt.close()


def plot_feature_importance(feature_importance, save_path='outputs/feature_importance.png'):
    """Plot feature importance"""
    if feature_importance is None:
        print("⚠️ No feature importance available")
        return
    
    plt.figure(figsize=(12, 8))
    
    # Top 10 features
    top_features = feature_importance.head(10)
    
    bars = plt.barh(range(len(top_features)), top_features['Importance'], color='teal', edgecolor='black')
    plt.yticks(range(len(top_features)), top_features['Feature'])
    plt.xlabel('Importance', fontsize=11, fontweight='bold')
    plt.title('Top 10 Most Important Features', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, top_features['Importance'])):
        plt.text(val, i, f' {val:.4f}', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✓ Feature importance saved to {save_path}")
    plt.close()


def generate_business_insights(impact_analysis, results, data):
    """Generate business insights report"""
    
    print("\n" + "="*70)
    print(" "*20 + "BUSINESS INSIGHTS REPORT")
    print("="*70)
    
    print("\n📊 1. ADVERTISING EFFECTIVENESS RANKING")
    print("-" * 70)
    for i, row in impact_analysis.iterrows():
        print(f"   {i+1}. {row['Channel']}")
        print(f"      • ROI: ${row['Coefficient']:.4f}K sales per $1K spent")
        print(f"      • Efficiency: {'High' if row['Coefficient'] > 0.05 else 'Medium' if row['Coefficient'] > 0.03 else 'Low'}")
    
    print("\n💡 2. KEY RECOMMENDATIONS")
    print("-" * 70)
    
    best_channel = impact_analysis.iloc[0]
    worst_channel = impact_analysis.iloc[-1]
    
    print(f"   ✓ INVEST MORE in {best_channel['Channel']}")
    print(f"     - Highest ROI: ${best_channel['Coefficient']:.4f}K per $1K")
    print(f"     - Recommended: Increase budget by 15-20%")
    
    print(f"\n   ⚠️ OPTIMIZE {worst_channel['Channel']}")
    print(f"     - Lower ROI: ${worst_channel['Coefficient']:.4f}K per $1K")
    print(f"     - Recommended: Reallocate or improve targeting")
    
    print("\n📈 3. SALES PERFORMANCE METRICS")
    print("-" * 70)
    print(f"   • Average Sales: ${data['Sales'].mean():.2f}K")
    print(f"   • Sales Range: ${data['Sales'].min():.2f}K - ${data['Sales'].max():.2f}K")
    print(f"   • Sales Std Dev: ${data['Sales'].std():.2f}K")
    
    print("\n🎯 4. OPTIMAL BUDGET ALLOCATION")
    print("-" * 70)
    total_avg_spend = data['TV'].mean() + data['Radio'].mean() + data['Newspaper'].mean()
    
    for i, row in impact_analysis.iterrows():
        channel = row['Channel']
        current_pct = (data[channel].mean() / total_avg_spend) * 100
        optimal_pct = (row['Coefficient'] / impact_analysis['Coefficient'].sum()) * 100
        
        print(f"   {channel}:")
        print(f"      Current: {current_pct:.1f}% of budget")
        print(f"      Suggested: {optimal_pct:.1f}% (based on ROI)")
        print(f"      Change: {'+' if optimal_pct > current_pct else ''}{optimal_pct - current_pct:.1f}%")
    
    print("\n🏆 5. MODEL PERFORMANCE")
    print("-" * 70)
    best_model = results.iloc[0]
    print(f"   • Best Model: {best_model['Model']}")
    print(f"   • R² Score: {best_model['R² Score']:.4f} ({best_model['R² Score']*100:.2f}% variance explained)")
    print(f"   • RMSE: ${best_model['RMSE']:.4f}K")
    print(f"   • MAE: ${best_model['MAE']:.4f}K")
    print(f"   • MAPE: {best_model['MAPE']:.2f}%")
    
    print("\n" + "="*70 + "\n")


def main():
    """Main analysis pipeline"""
    
    print("\n" + "="*70)
    print(" "*15 + "SALES PREDICTION ANALYSIS & INSIGHTS")
    print("="*70)
    
    setup_plot_style()
    
    # Configuration
    DATA_PATH = "advertising.csv"
    MODEL_PATH = "models/sales_prediction_model.pkl"
    
    # Load and process data
    print("\n🔄 Loading and processing data...")
    X_train, X_test, y_train, y_test, processor = process_data_pipeline(
        filepath=DATA_PATH,
        use_scaling=True,
        engineer_features_flag=True
    )
    
    # Train models
    print("\n🔄 Training models...")
    model_trainer = SalesPredictionModel()
    model_trainer.initialize_models()
    results = model_trainer.train_all_models(X_train, y_train, X_test, y_test)
    
    # Generate visualizations
    print("\n🔄 Generating visualizations...")
    print("-" * 70)
    
    plot_correlation_matrix(processor.data)
    plot_feature_distributions(processor.data)
    plot_scatter_relationships(processor.data)
    plot_model_comparison(results)
    plot_predictions_vs_actual(model_trainer.best_model, X_test, y_test)
    
    # Feature importance
    feature_names = processor.get_feature_importance_data()
    feature_importance = model_trainer.get_feature_importance(feature_names)
    plot_feature_importance(feature_importance)
    
    # Impact analysis
    impact_analysis = model_trainer.analyze_advertising_impact(
        X_train, y_train, feature_names
    )
    
    # Generate business insights
    generate_business_insights(impact_analysis, results, processor.data)
    
    # Save results to CSV
    print("🔄 Saving results...")
    print("-" * 70)
    
    os.makedirs('outputs', exist_ok=True)
    results.to_csv('outputs/model_results.csv', index=False)
    print("✓ Model results saved to outputs/model_results.csv")
    
    if feature_importance is not None:
        feature_importance.to_csv('outputs/feature_importance.csv', index=False)
        print("✓ Feature importance saved to outputs/feature_importance.csv")
    
    impact_analysis.to_csv('outputs/advertising_impact.csv', index=False)
    print("✓ Advertising impact saved to outputs/advertising_impact.csv")
    
    print("\n" + "="*70)
    print(" "*20 + "ANALYSIS COMPLETED! ✓")
    print("="*70)
    print("\n📁 All outputs saved to 'outputs/' folder")
    print("   • Visualizations: PNG files")
    print("   • Data tables: CSV files")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error during analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
