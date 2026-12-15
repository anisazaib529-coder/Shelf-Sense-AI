# Shelf Sense AI

**An AI-assisted retail intelligence prototype for grocery stores and supermarkets.**

Shelf Sense AI brings inventory monitoring, sales analytics, customer demand tracking, demand forecasting, smart replenishment estimates, and an early shelf-image inspection demo into one Streamlit application.

> **Project status:** Working prototype using synthetic/demo data. It is not connected to a live supermarket database, supplier system, or point-of-sale system.

## Features

### 1. Retail Dashboard
- Total products and stock units
- Estimated inventory value
- Low-stock alerts
- Stock distribution by category
- Inventory health overview

### 2. Inventory Management
- Product and stock overview
- Search and filtering
- Low-stock identification

### 3. Customer Demand Tracker
- Record products customers request when unavailable
- Keep a customer request history
- Count frequently requested products
- Distinguish products not listed in the catalogue from products that are out of stock, according to the app's availability checks

### 4. AI Demand Forecasting
- Random Forest regression model trained on historical sample sales
- Date and historical-demand features
- Seven-day product demand forecast
- MAE and RMSE model evaluation during training

### 5. Smart Reordering
- Uses recent average daily sales
- Lets the user set supplier lead time and a safety-stock allowance
- Estimates target stock and suggested replenishment quantity

### 6. Shelf Image Inspection
- Upload JPG or PNG shelf images
- OpenCV-based edge-density analysis
- Highlights low-detail image regions for manual review

**Shelf image inspection limitation:** The current implementation is a basic computer-vision demonstration. It does not identify products or reliably detect empty shelf spaces. Orange highlights indicate low visual edge detail only.

## Project Structure

```text
shelf_sense_ai/
├── data/
│   ├── products.csv
│   ├── inventory.csv
│   ├── sales.csv
│   └── customer_requests.csv   # created when the first request is saved
├── models/
│   └── demand_model.pkl        # created after model training
├── modules/
│   ├── inventory.py
│   └── demand_forecasting.py
├── assets/
├── app.py
├── generate_data.py
├── explore_data.py
└── requirements.txt
```

## Requirements

Python 3.10 or newer is recommended. Install the packages from the project folder:

```powershell
python -m pip install -r requirements.txt
```

The project uses packages including:
- pandas
- numpy
- matplotlib
- plotly
- streamlit
- scikit-learn
- opencv-python
- pillow
- joblib

## Run the project

Open PowerShell or the VS Code terminal and move into the project folder:

```powershell
cd C:\Users\dell\Desktop\shelf_sense_ai
```

Train and save the demand forecasting model:

```powershell
python modules/demand_forecasting.py
```

Start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Data and model notes

- The included product, inventory, and sales datasets are generated sample data.
- Forecast results and evaluation scores are demonstrations on synthetic data; they should not be treated as evidence of real-world forecasting accuracy.
- Smart reordering is a planning estimate based on recent sales, selected lead time, and safety-stock days. It does not account for every real procurement constraint.
- Customer request records are only as complete as the entries staff make.
- Shelf image inspection requires human confirmation.

## Suggested future improvements

1. Train and evaluate forecasting models on real, time-stamped store sales data.
2. Use time-based validation and compare baseline forecasts with multiple ML models.
3. Add a trained object-detection model for product and empty-space detection.
4. Include supplier lead times, minimum order quantities, pack sizes, and delivery schedules in replenishment planning.
5. Add user accounts, permissions, and a persistent database.
6. Connect to a real point-of-sale or inventory system.

## Project purpose

The goal of Shelf Sense AI is to help retailers make more informed decisions by bringing stock information, sales patterns, and customer requests together in one accessible dashboard.
