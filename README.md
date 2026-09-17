# 🚗 ResaleValue Predictor - AI Used Vehicle Depreciation Visualizer (Indian Rupees ₹ Edition)

**ResaleValue Predictor** is a full-stack Machine Learning web application that estimates the resale price of used vehicles in **Indian Rupees (₹)** and forecasts their **5-year depreciation curve** (Year 0 through Year 5) using dynamic regression models trained on custom dataset records.

---

## 📁 Project Architecture & Directory Structure

```text
ML project sem7/
├── model/
│   ├── dataset.csv       # Custom vehicle market dataset
│   ├── train.py          # ML pipeline: data cleaning, feature engineering, model training & export
│   ├── model.pkl         # Serialized best-performing ML model (Random Forest)
│   ├── preprocessor.pkl  # Serialized ColumnTransformer (OneHotEncoder + StandardScaler)
│   ├── brand_models.json # Brand-to-Model hierarchy dictionary for dynamic UI dropdowns
│   └── requirements.txt  # Python packages required for model training
├── backend/
│   ├── main.py           # FastAPI application & REST API endpoints (/predict, /health, /brand-models)
│   └── requirements.txt  # Python packages required for FastAPI backend server
├── frontend/
│   ├── index.html        # Modern responsive UI & Chart.js integration
│   ├── style.css         # Glassmorphic Dark UI theme & custom styling
│   └── script.js         # Client-side API fetch controller & dynamic dropdown handler
└── README.md             # Complete project documentation & execution guide
```

---

## 🧠 Machine Learning Pipeline Breakdown

For academic presentation and evaluation, the ML workflow in [`model/train.py`](file:///d:/coding%20files/ML%20project%20sem7/model/train.py) implements:

1. **Custom Dataset Parsing**:
   - Parses 570+ vehicle records across 48 global brands from `model/dataset.csv`.
   - Cleans mileage (`"51,000 mi."` $\rightarrow$ kilometers) and converts prices to Indian Rupees (₹).
2. **Feature Engineering**:
   - Computes vehicle `age = 2026 - manufacture_year` as a direct numerical feature.
3. **Data Preprocessing**:
   - Categorical features (`brand`, `fuel_type`) are encoded via `OneHotEncoder(handle_unknown='ignore')`.
   - Numerical features (`age`, `km_driven`) are scaled using `StandardScaler()`.
4. **Model Training & Comparison**:
   - Trains `LinearRegression` vs `RandomForestRegressor`.
   - Evaluates R² score and MAE in Rupees.
   - Automatically serializes `model.pkl`, `preprocessor.pkl`, and exports `brand_models.json`.

---

## 🚀 Step-by-Step Setup & Run Guide

### 1️⃣ Install Dependencies

```bash
# Install model dependencies
pip install -r model/requirements.txt

# Install backend dependencies
pip install -r backend/requirements.txt
```

---

### 2️⃣ Train the Machine Learning Model

```bash
python model/train.py
```

---

### 3️⃣ Start the FastAPI Backend Server

```bash
python -m uvicorn backend.main:app --reload --port 8000
```

- **Health Check Endpoint**: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- **Brand Models Hierarchy**: [http://127.0.0.1:8000/brand-models](http://127.0.0.1:8000/brand-models)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

### 4️⃣ Open the Frontend Web Application

```bash
python -m http.server 3000 --directory frontend
```
Visit **[http://127.0.0.1:3000](http://127.0.0.1:3000)** in your web browser.

---

## ⚡ API Endpoint Reference

### `POST /predict`

**Request Payload:**
```json
{
  "brand": "Toyota",
  "model_name": "Supra 3.0 Premium",
  "manufacture_year": 2021,
  "km_driven": 20000,
  "fuel_type": "Gasoline",
  "owner_count": 1
}
```

**Response Payload:**
```json
{
  "status": "success",
  "brand": "Toyota",
  "model_name": "Supra 3.0 Premium",
  "current_year": 2026,
  "current_price": 3715597.92,
  "depreciation_curve": [
    {
      "year_offset": 0,
      "calendar_year": 2026,
      "year_label": "Now (Year 0)",
      "predicted_km": 20000.0,
      "predicted_price": 3715597.92
    },
    {
      "year_offset": 1,
      "calendar_year": 2027,
      "year_label": "+1 Yr (2027)",
      "predicted_km": 30000.0,
      "predicted_price": 4040874.92
    },
    {
      "year_offset": 5,
      "calendar_year": 2031,
      "year_label": "+5 Yr (2031)",
      "predicted_km": 70000.0,
      "predicted_price": 3121277.25
    }
  ]
}
```

---

## 🛠️ Technologies Used

- **Machine Learning**: `scikit-learn`, `pandas`, `numpy`, `joblib`
- **Backend API**: `FastAPI`, `uvicorn`, `pydantic`, `python-multipart`
- **Frontend**: Vanilla HTML5, CSS3 (Glassmorphic Dark UI), JavaScript (ES6 `fetch`), `Chart.js` via CDN
