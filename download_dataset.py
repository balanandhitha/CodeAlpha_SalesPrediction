"""
Dataset Download Information
This file documents the dataset source and provides information about the data
"""

# Dataset Information
DATASET_NAME = "Advertising.csv"
DATASET_URL = "https://www.kaggle.com/datasets/bumba5341/advertisingcsv"
DATASET_SIZE = "200 records"
DATASET_FEATURES = ["TV", "Radio", "Newspaper", "Sales"]

# Description
DESCRIPTION = """
The Advertising dataset contains information about advertising spending across
different media channels and the corresponding sales generated.

Features:
- TV: Advertising budget spent on TV (in thousands of dollars)
- Radio: Advertising budget spent on Radio (in thousands of dollars)  
- Newspaper: Advertising budget spent on Newspaper (in thousands of dollars)
- Sales: Sales generated (in thousands of units) - Target Variable

This classic dataset is widely used for regression analysis and understanding
the relationship between advertising spend and sales performance.
"""

# Dataset Statistics
STATISTICS = {
    "Total Records": 200,
    "Features": 4,
    "Missing Values": 0,
    "Data Type": "Numerical (continuous)",
    "Use Case": "Regression, Sales Prediction, Marketing Analytics"
}

def print_info():
    """Print dataset information"""
    print("="*70)
    print("DATASET INFORMATION")
    print("="*70)
    print(f"\nName: {DATASET_NAME}")
    print(f"Source: {DATASET_URL}")
    print(f"Size: {DATASET_SIZE}")
    print(f"Features: {', '.join(DATASET_FEATURES)}")
    print(f"\nDescription: {DESCRIPTION}")
    print("\nStatistics:")
    for key, value in STATISTICS.items():
        print(f"  - {key}: {value}")
    print("="*70)

if __name__ == "__main__":
    print_info()
    print("\n📝 Note: The dataset is already included in this project as 'advertising.csv'")
    print("   No additional download required!")
