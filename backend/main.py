"""
ResaleValue Predictor - FastAPI Backend API with Custom Database & Retraining Support
======================================================================================
This backend service loads the trained scikit-learn Machine Learning model 
and preprocessor artifacts, exposes REST API endpoints for predictions,
brand-model dropdown suggestions, and online custom dataset retraining.
"""

import os
import json
import subprocess
from contextlib import asynccontextmanager
from typing import List, Optional, Dict
import pandas as pd
import numpy as np
import joblib

from fastapi import FastAPI, HTTPException, UploadFile, File, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

CURRENT_YEAR = 2026

# Global references for loaded artifacts
model = None
preprocessor = None
brand_models_cache: Dict[str, List[str]] = {}

def get_artifact_paths():
    """
    Locates model.pkl, preprocessor.pkl, and brand_models.json relative to backend/ or root dir.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    model_path = os.path.join(base_dir, "..", "model", "model.pkl")
    preprocessor_path = os.path.join(base_dir, "..", "model", "preprocessor.pkl")
    brand_models_path = os.path.join(base_dir, "..", "model", "brand_models.json")
    csv_path = os.path.join(base_dir, "..", "model", "dataset.csv")

    if not os.path.exists(model_path):
        model_path = os.path.join(base_dir, "model.pkl")
        preprocessor_path = os.path.join(base_dir, "preprocessor.pkl")
        brand_models_path = os.path.join(base_dir, "brand_models.json")
        csv_path = os.path.join(base_dir, "dataset.csv")

    return model_path, preprocessor_path, brand_models_path, csv_path


def load_artifacts():
    """
    Helper function to load model, preprocessor, and brand-models mapping.
    """
    global model, preprocessor, brand_models_cache
    model_path, preprocessor_path, brand_models_path, _ = get_artifact_paths()
    
    print(f"[INFO] Loading ML model from: {model_path}")
    print(f"[INFO] Loading Preprocessor from: {preprocessor_path}")
    
    if os.path.exists(model_path) and os.path.exists(preprocessor_path):
        try:
            model = joblib.load(model_path)
            preprocessor = joblib.load(preprocessor_path)
            print("[SUCCESS] Successfully loaded model and preprocessor artifacts.")
        except Exception as e:
            print(f"[ERROR] Error loading artifacts: {e}")

    if os.path.exists(brand_models_path):
        try:
            with open(brand_models_path, 'r', encoding='utf-8') as f:
                brand_models_cache = json.load(f)
            print("[SUCCESS] Loaded brand-to-models JSON mapping cache.")
        except Exception as e:
            print(f"[WARNING] Could not read brand_models.json: {e}")
    else:
        # Default fallback brand models dictionary
        brand_models_cache = {
            'Maruti Suzuki': ['Swift', 'Baleno', 'Brezza', 'Dzire', 'Ertiga'],
            'Tata': ['Nexon', 'Harrier', 'Safari', 'Punch', 'Altroz'],
            'Mahindra': ['Thar', 'XUV700', 'Scorpio-N', 'Bolero'],
            'Toyota': ['Fortuner', 'Innova Crysta', 'Camry', 'Urban Cruiser', 'Corolla'],
            'Honda': ['City', 'Civic', 'Amaze', 'CR-V', 'Accord'],
            'Hyundai': ['Creta', 'i20', 'Verna', 'Tucson', 'Venue'],
            'BMW': ['3 Series', '5 Series', 'X1', 'X3', 'X5'],
            'Mercedes-Benz': ['C-Class', 'E-Class', 'GLC', 'GLE'],
            'Audi': ['A4', 'A6', 'Q3', 'Q5'],
            'Tesla': ['Model 3', 'Model Y', 'Model S']
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    print("Shutting down FastAPI service...")

# Instantiate FastAPI application
app = FastAPI(
    title="ResaleValue Predictor API",
    description="Backend API for predicting 5-year vehicle resale price depreciation curve with custom dataset support",
    version="1.1.0",
    lifespan=lifespan
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request Payload Schema
class PredictionRequest(BaseModel):
    brand: str = Field(..., example="Toyota", description="Vehicle Manufacturer Brand")
    model_name: Optional[str] = Field("Camry", example="Camry", description="Specific Model Name")
    manufacture_year: int = Field(..., ge=1990, le=CURRENT_YEAR, example=2021, description="Year of Manufacture")
    km_driven: float = Field(..., ge=0, example=45000, description="Total Odometer Kilometers Driven")
    fuel_type: str = Field(..., example="Petrol", description="Fuel Type: Petrol, Diesel, Electric, CNG")
    owner_count: int = Field(..., ge=1, le=10, example=1, description="Number of Previous Owners")

class YearlyPrediction(BaseModel):
    year_offset: int
    calendar_year: int
    year_label: str
    predicted_km: float
    predicted_price: float

class PredictionResponse(BaseModel):
    status: str
    brand: str
    model_name: str
    current_year: int
    current_price: float
    depreciation_curve: List[YearlyPrediction]


@app.get("/", status_code=status.HTTP_200_OK)
def root():
    is_ready = (model is not None) and (preprocessor is not None)
    return {
        "app": "ResaleValue Predictor API",
        "version": "1.1.0",
        "status": "online",
        "model_ready": is_ready,
        "endpoints": {
            "root": "/",
            "health": "/health",
            "brand_models": "/brand-models",
            "predict": "/predict (POST)",
            "upload_dataset": "/upload-dataset (POST multipart/form-data)",
            "swagger_docs": "/docs"
        }
    }


@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    is_ready = (model is not None) and (preprocessor is not None)
    return {
        "status": "healthy" if is_ready else "degraded",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "brand_count": len(brand_models_cache),
        "message": "Ready to serve predictions." if is_ready else "Model files missing. Please run train.py."
    }


@app.get("/brand-models", status_code=status.HTTP_200_OK)
def get_brand_models():
    """
    Returns available brands and their corresponding model names for dynamic UI dropdowns.
    """
    if not brand_models_cache:
        load_artifacts()
    
    return {
        "status": "success",
        "brands": sorted(list(brand_models_cache.keys())),
        "brand_models": brand_models_cache
    }


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_resale_value(req: PredictionRequest):
    global model, preprocessor
    
    if model is None or preprocessor is None:
        load_artifacts()
        if model is None or preprocessor is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Machine Learning model and preprocessor are not loaded. Please execute model/train.py first."
            )

    try:
        current_vehicle_age = CURRENT_YEAR - req.manufacture_year
        depreciation_curve = []
        ANNUAL_KM_INCREMENT = 10000.0

        for year_offset in range(6):
            proj_age = current_vehicle_age + year_offset
            proj_km = req.km_driven + (year_offset * ANNUAL_KM_INCREMENT)
            
            input_data = pd.DataFrame([{
                'brand': req.brand,
                'fuel_type': req.fuel_type,
                'age': proj_age,
                'km_driven': proj_km,
                'owner_count': req.owner_count
            }])
            
            processed_features = preprocessor.transform(input_data)
            raw_prediction = float(model.predict(processed_features)[0])
            
            # Floor price at minimum ₹50,000
            floored_price = max(50000.0, round(raw_prediction, 2))
            label = "Now (Year 0)" if year_offset == 0 else f"+{year_offset} Yr ({CURRENT_YEAR + year_offset})"
            
            depreciation_curve.append(YearlyPrediction(
                year_offset=year_offset,
                calendar_year=CURRENT_YEAR + year_offset,
                year_label=label,
                predicted_km=proj_km,
                predicted_price=floored_price
            ))

        return PredictionResponse(
            status="success",
            brand=req.brand,
            model_name=req.model_name or "Standard Model",
            current_year=CURRENT_YEAR,
            current_price=depreciation_curve[0].predicted_price,
            depreciation_curve=depreciation_curve
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )


@app.post("/upload-dataset", status_code=status.HTTP_200_OK)
async def upload_custom_dataset(file: UploadFile = File(...)):
    """
    Accepts a custom CSV dataset, saves it to model/dataset.csv, and triggers automatic model retraining.
    """
    if not file.filename.endswith('.csv'):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only CSV files (.csv) are supported."
        )

    _, _, _, csv_path = get_artifact_paths()
    train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model", "train.py")
    if not os.path.exists(train_script):
        train_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.py")

    try:
        content = await file.read()
        # Save custom dataset to disk
        with open(csv_path, "wb") as f:
            f.write(content)
        
        print(f"[INFO] Custom dataset saved to {csv_path}. Initiating retraining script...")
        
        # Execute training pipeline
        process = subprocess.run(
            ["python", train_script],
            capture_output=True,
            text=True,
            check=True
        )
        
        # Reload updated model into memory
        load_artifacts()

        return {
            "status": "success",
            "filename": file.filename,
            "message": "Custom dataset uploaded successfully and Machine Learning model retrained!",
            "training_output": process.stdout[-400:]  # Return summary logs
        }

    except subprocess.CalledProcessError as err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Retraining failed: {err.stderr or err.stdout}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload error: {str(e)}"
        )
