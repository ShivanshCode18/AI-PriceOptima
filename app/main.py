from fastapi import FastAPI
from pydantic import BaseModel
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Dynamic Pricing API")

# Allow CORS for dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PricingRequest(BaseModel):
    price: float
    inventory: int
    day_of_week: int

@app.post("/pricing/predict")
def predict_price(req: PricingRequest):
    price = req.price
    cost = price * 0.50 # Baseline assumption
    
    # ---------------------------------------------------------
    # ADVANCED ML MODEL PIPELINE WIRING (MILESTONE 5)
    # ---------------------------------------------------------
    try:
        import xgboost as xgb
        import pandas as pd
        import numpy as np
        import pickle
        import os
        
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_path = os.path.join(base_dir, "app", "models", "xgboost_model.pkl")
        
        if os.path.exists(model_path):
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            # Construct standard feature vector payload
            features = {
                "price": price,
                "cost": cost,
                "inventory_pressure": max(0.1, min(2.0, req.inventory / 100)),
                "demand_ratio": 1.0,
                "competitor_gap": 0.0,
                "is_weekend": 1 if req.day_of_week >= 5 else 0,
                "traffic_intensity": 0.5,
                "category": 1,
                "region": 1,
                "seasonality": 1,
                "weather_condition": 1,
                "holiday/promotion": 0
            }
            
            df_cand = pd.DataFrame([features])
            
            # Dynamically resolve missing columns based on training signature
            if hasattr(model, "feature_names_in_"):
                expected_cols = model.feature_names_in_
                for c in expected_cols:
                    if c not in df_cand.columns:
                        df_cand[c] = 0.0
                df_cand = df_cand[expected_cols]
                
            # Perform matrix price simulation
            multipliers = np.linspace(0.8, 1.25, 9)
            best_revenue = -1
            best_price = price
            
            for mult in multipliers:
                cand_price = price * mult
                df_cand["price"] = cand_price
                
                # Rule Guard: Profit Floor
                if cand_price >= cost * 1.15:
                    pred_demand = max(model.predict(df_cand)[0], 0)
                    sim_revenue = pred_demand * cand_price
                    if sim_revenue > best_revenue:
                        best_revenue = sim_revenue
                        best_price = cand_price
                        
            return {
                "original_price": req.price, 
                "dynamic_price": round(best_price, 2),
                "inventory": req.inventory,
                "day_of_week": req.day_of_week,
                "engine": "Machine Learning (XGBoost)"
            }
    except Exception as e:
        print(f"ML Engine Fallback | Reason: {e}")
        pass
        
    # ---------------------------------------------------------
    # RULE-BASED ENGINE FALLBACK (MILESTONE 4)
    # ---------------------------------------------------------
    
    # Apply time rule (>=5 represents weekend - Saturday=5, Sunday=6)
    if req.day_of_week >= 5:
        price *= 1.10
    
    # Apply inventory rule
    if req.inventory < 50:
        price *= 1.15
    elif req.inventory > 200:
        price *= 0.90
        
    # Price floor guard
    min_allowed = cost * 1.10
    price = max(price, min_allowed)
        
    return {
        "original_price": req.price, 
        "dynamic_price": round(price, 2),
        "inventory": req.inventory,
        "day_of_week": req.day_of_week,
        "engine": "Rule-Based Engine"
    }

import csv
import json
from collections import defaultdict
from datetime import datetime

@app.get("/kpi")
def get_kpi():
    """
    Returns aggregated KPIs comparing Baseline, Rule-Based, and ML Pricing models.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m4_path = os.path.join(base_dir, "Outputs", "milestone4_output.csv")
    m5_path = os.path.join(base_dir, "Outputs", "milestone5_output.csv")
    fallback_path = os.path.join(base_dir, "Outputs", "baseline_pricing_output.csv")
    
    file_path = m4_path if os.path.exists(m4_path) else fallback_path
    if not os.path.exists(file_path):
        return {"error": "KPI data not available yet. Please run the master data pipeline."}
        
    has_ml = os.path.exists(m5_path)
    
    base_revenue = 0.0
    rule_revenue = 0.0
    ml_revenue = 0.0
    sum_base_price = 0.0
    sum_rule_price = 0.0
    sum_ml_price = 0.0
    total_units_sold = 0
    row_count = 0
    
    daily_stats = defaultdict(lambda: {
        "sum_base_price": 0.0, 
        "sum_rule_price": 0.0, 
        "sum_ml_price": 0.0, 
        "rule_revenue": 0.0,
        "ml_revenue": 0.0,
        "count": 0
    })
    
    f_rule = open(file_path, mode='r', encoding='utf-8')
    f_ml = open(m5_path, mode='r', encoding='utf-8') if has_ml else None
    
    try:
        reader_rule = csv.DictReader(f_rule)
        reader_ml = csv.DictReader(f_ml) if f_ml else []
        
        from itertools import zip_longest
        for r_rule, r_ml in zip_longest(reader_rule, reader_ml):
            if not r_rule:
                break
            
            try:
                is_m4 = 'static_price' in r_rule
                
                if is_m4:
                    base_price = float(r_rule.get('static_price', 0))
                    if base_price == 0:
                        base_price = float(r_rule.get('price', 0))
                    units = float(r_rule.get('units_sold', 0))
                    rule_price = float(r_rule.get('dynamic_price', 0))
                    b_rev = float(r_rule.get('static_revenue', 0))
                    if b_rev == 0:
                        b_rev = base_price * units
                    r_rev = float(r_rule.get('dynamic_revenue', 0))
                else:
                    base_price = float(r_rule.get('price', 0))
                    units = float(r_rule.get('units_sold', 0))
                    rule_price = float(r_rule.get('dynamic_price', 0))
                    b_rev = base_price * units
                    r_rev = float(r_rule.get('baseline_revenue', 0))
                
                base_revenue += b_rev
                rule_revenue += r_rev
                sum_base_price += base_price
                sum_rule_price += rule_price
                total_units_sold += int(units)
                row_count += 1
                
                ml_p = 0.0
                ml_rev = 0.0
                if r_ml:
                    ml_p = float(r_ml.get('ml_price', 0))
                    ml_rev = float(r_ml.get('ml_revenue', 0))
                    ml_revenue += ml_rev
                    sum_ml_price += ml_p
                
                date_str = r_rule.get('date', '')
                if date_str:
                    try:
                        if '-' in date_str:
                            dt_obj = datetime.strptime(date_str, "%Y-%m-%d")
                        else:
                            dt_obj = datetime.strptime(date_str, "%m/%d/%Y")
                        date_key = dt_obj.strftime("%Y-%m-%d")
                        
                        daily_stats[date_key]["sum_base_price"] += base_price
                        daily_stats[date_key]["sum_rule_price"] += rule_price
                        daily_stats[date_key]["rule_revenue"] += r_rev
                        daily_stats[date_key]["count"] += 1
                        
                        if r_ml:
                            daily_stats[date_key]["sum_ml_price"] += ml_p
                            daily_stats[date_key]["ml_revenue"] += ml_rev
                    except Exception:
                        date_key = date_str[:10]
                        daily_stats[date_key]["sum_base_price"] += base_price
                        daily_stats[date_key]["sum_rule_price"] += rule_price
                        daily_stats[date_key]["rule_revenue"] += r_rev
                        daily_stats[date_key]["count"] += 1
                        if r_ml:
                            daily_stats[date_key]["sum_ml_price"] += ml_p
                            daily_stats[date_key]["ml_revenue"] += ml_rev
            except Exception:
                pass
    finally:
        f_rule.close()
        if f_ml:
            f_ml.close()
            
    if row_count == 0:
        return {"error": "No valid data found."}
        
    avg_base = sum_base_price / row_count
    avg_rule = sum_rule_price / row_count
    avg_ml = sum_ml_price / row_count if has_ml else 0.0
    
    kpis = {
        "total_revenue_baseline": round(base_revenue, 2),
        "total_revenue_rule": round(rule_revenue, 2),
        "total_revenue_ml": round(ml_revenue, 2) if has_ml else None,
        "rule_uplift_percent": round(((rule_revenue - base_revenue) / base_revenue) * 100, 2) if base_revenue > 0 else 0,
        "ml_uplift_percent": round(((ml_revenue - base_revenue) / base_revenue) * 100, 2) if base_revenue > 0 and has_ml else None,
        "avg_base_price": round(avg_base, 2),
        "avg_rule_price": round(avg_rule, 2),
        "avg_ml_price": round(avg_ml, 2) if has_ml else None,
        "total_units_sold": total_units_sold
    }
    
    chart_data = []
    for date_key in sorted(daily_stats.keys()):
        stats = daily_stats[date_key]
        count = stats["count"]
        if count > 0:
            item = {
                "date": date_key,
                "avg_base_price": round(stats["sum_base_price"] / count, 2),
                "avg_rule_price": round(stats["sum_rule_price"] / count, 2),
                "rule_revenue": round(stats["rule_revenue"], 2)
            }
            if has_ml:
                item["avg_ml_price"] = round(stats["sum_ml_price"] / count, 2)
                item["ml_revenue"] = round(stats["ml_revenue"], 2)
            chart_data.append(item)
            
    kpis["chart_data"] = chart_data[-30:]
    
    return kpis

@app.get("/ml-metadata")
def get_ml_metadata():
    """
    Returns the champion ML model training metadata including SHAP values and Optuna search history.
    """
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    meta_path = os.path.join(base_dir, "app", "models", "model_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, 'r') as f:
            return json.load(f)
    return {"error": "Model metadata not available yet. Run the training script."}

@app.get("/health")
def health_check():
    return {"status": "healthy"}
