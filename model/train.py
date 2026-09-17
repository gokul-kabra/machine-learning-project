"""
ResaleValue Predictor - Model Training Pipeline for Custom User CSV
====================================================================
Parses the user's custom vehicle dataset (model/dataset.csv), performs 
data cleaning, feature engineering, preprocessing, training, and artifact export.
"""

import os
import re
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Set random seed for reproducibility
np.random.seed(42)

CURRENT_YEAR = 2026

def clean_mileage_val(val):
    """
    Cleans mileage strings like '"51,000 mi."' or '952 mi.' into numeric miles/km.
    """
    if pd.isna(val):
        return 50000.0
    val_str = str(val)
    # Extract digits and decimals
    cleaned = re.sub(r'[^\d.]', '', val_str)
    try:
        miles = float(cleaned)
        # Convert miles to kilometers: 1 mile = 1.60934 km
        return miles * 1.60934
    except ValueError:
        return 50000.0

def clean_price_val(val):
    """
    Cleans price strings like '"$10,300"' or '$38,005' and converts to Indian Rupees (INR).
    Conversion rate: 1 USD = 83 INR
    """
    if pd.isna(val):
        return np.nan
    val_str = str(val)
    cleaned = re.sub(r'[^\d.]', '', val_str)
    try:
        usd_price = float(cleaned)
        return round(usd_price * 83.0, 2)
    except ValueError:
        return np.nan

def load_and_preprocess_user_csv(csv_path):
    """
    Loads and cleans user's custom CSV dataset.
    """
    print(f"[INFO] Reading custom dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Normalize column names
    col_map = {
        'model': 'model_name',
        'model_year': 'manufacture_year',
        'milage': 'mileage_raw',
        'price': 'price_raw'
    }
    df.rename(columns=col_map, inplace=True)

    # Fill missing values
    df['brand'] = df['brand'].fillna('Unknown')
    df['model_name'] = df['model_name'].fillna('Standard Model')
    df['manufacture_year'] = pd.to_numeric(df['manufacture_year'], errors='coerce').fillna(2018).astype(int)
    df['fuel_type'] = df['fuel_type'].fillna('Gasoline').replace({'': 'Gasoline', '–': 'Gasoline'})

    # Clean mileage and price
    df['km_driven'] = df['mileage_raw'].apply(clean_mileage_val)
    df['current_price'] = df['price_raw'].apply(clean_price_val)

    # Drop rows without valid target price
    df = df.dropna(subset=['current_price'])
    df = df[df['current_price'] > 500]

    # Calculate vehicle age
    df['age'] = CURRENT_YEAR - df['manufacture_year']
    df['owner_count'] = 1  # Default owner count baseline

    print(f"[SUCCESS] Cleaned dataset with {len(df)} valid records.")
    return df

def extract_brand_models_mapping(df):
    """
    Extracts brand to model names hierarchy dictionary from dataset.
    """
    mapping = {}
    grouped = df.groupby('brand')['model_name'].unique()
    for brand, models in grouped.items():
        sorted_models = sorted([str(m) for m in models if pd.notna(m) and str(m).strip()])
        if sorted_models:
            mapping[str(brand)] = sorted_models

    return mapping

def main():
    print("==================================================")
    print("      RESALE VALUE PREDICTOR - TRAINING PIPELINE  ")
    print("==================================================")
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, 'dataset.csv')
    model_path = os.path.join(base_dir, 'model.pkl')
    preprocessor_path = os.path.join(base_dir, 'preprocessor.pkl')
    brand_models_path = os.path.join(base_dir, 'brand_models.json')

    # Step 1: Load and Clean Dataset
    df = load_and_preprocess_user_csv(csv_path)

    # Step 2: Extract & Export Brand-Model Mapping JSON
    print("\n[2/6] Extracting Brand -> Model hierarchy...")
    brand_models_dict = extract_brand_models_mapping(df)
    with open(brand_models_path, 'w', encoding='utf-8') as f:
        json.dump(brand_models_dict, f, indent=2)
    print(f" - Exported Brand-Models mapping with {len(brand_models_dict)} brands to: {brand_models_path}")

    # Step 3: Feature & Target selection
    categorical_features = ['brand', 'fuel_type']
    numerical_features = ['age', 'km_driven']
    
    X = df[categorical_features + numerical_features]
    y = df['current_price']

    # Step 4: Preprocessing Pipeline setup
    print("\n[4/6] Setting up Preprocessing Transformers...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_features),
            ('num', StandardScaler(), numerical_features)
        ]
    )

    # Step 5: Train-Test Split (80% Train, 20% Test)
    print("\n[5/6] Training & Comparing Models...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest Regressor': RandomForestRegressor(n_estimators=100, random_state=42)
    }

    results = {}
    best_model_name = None
    best_r2 = -float('inf')
    best_model_obj = None

    for name, model in models.items():
        model.fit(X_train_processed, y_train)
        y_pred = model.predict(X_test_processed)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        
        results[name] = {'r2': r2, 'mae': mae, 'model': model}
        
        print(f" -> {name}:")
        print(f"    - R^2 Score: {r2:.4f} (Higher is better, max 1.0)")
        print(f"    - MAE: {mae:.2f}")
        
        if r2 > best_r2:
            best_r2 = r2
            best_model_name = name
            best_model_obj = model

    print(f"\n[BEST MODEL] Selected: '{best_model_name}' with R^2 = {best_r2:.4f}")

    # Step 6: Serialize Artifacts
    print(f"\n[6/6] Serializing artifacts...")
    joblib.dump(best_model_obj, model_path)
    joblib.dump(preprocessor, preprocessor_path)
    
    print(f" - Saved trained model to: {model_path}")
    print(f" - Saved fitted preprocessor to: {preprocessor_path}")
    print("\n[SUCCESS] Training complete! Artifacts ready for FastAPI backend.")

if __name__ == '__main__':
    main()
