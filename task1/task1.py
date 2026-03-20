import os
import sys
import pandas as pd
import numpy as np

try:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
except ImportError as e:
    print(f"Error importing scikit-learn models: {e}")
    print("Please install scikit-learn: pip install scikit-learn")
    sys.exit(1)

def ensure_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

# PART A: Load & Split Data
def load_and_split_data(filepath):
    """
    Loads the cleaned dataset, converts date column to datetime,
    and splits into train and test sets based on specified dates.
    """
    print("Loading cleaned dataset...")
    df = pd.read_csv(filepath, low_memory=False)
    
    print("Converting date to datetime...")
    df['date'] = pd.to_datetime(df['date'])
    
    # Sort primarily to help with feature engineering involving time (e.g., trend)
    df = df.sort_values(by=['city_name', 'product_name', 'date'])
    
    print("Splitting into train (Aug 1 - Oct 17) and test (Oct 18 - Oct 31)...")
    train_mask = (df['date'] >= '2025-08-01') & (df['date'] <= '2025-10-17')
    test_mask = (df['date'] >= '2025-10-18') & (df['date'] <= '2025-10-31')
    
    train_df = df[train_mask].copy()
    test_df = df[test_mask].copy()
    
    print(f"Train set shape: {train_df.shape}")
    print(f"Test set shape: {test_df.shape}")
    
    return train_df, test_df, df

# PART B: Feature Engineering
def create_features(df):
    """
    Creates new predictive features for restock modeling with business logic.
    """
    print("Creating features...")
    # 1. days_until_stockout: When will we run out?
    df['days_until_stockout'] = np.where(df['units_sold_l30d_drr'] > 0, 
                                         df['stock_at_darkstores'] / df['units_sold_l30d_drr'], 
                                         999)
    # 2. safety_stock_buffer: Buffer for variability
    df['safety_stock_buffer'] = df['units_sold_l30d_drr'] * df['average_lead_time'] * 1.2
    
    # 3. stockout_risk: Urgency signal
    df['stockout_risk'] = (df['days_until_stockout'] < df['average_lead_time']).astype(int)
    
    # 4. recent_demand_trend: Compare last 7 days vs previous 7 days
    # Using shift on product/city group since data is daily
    df['prev_7d_drr'] = df.groupby(['city_name', 'product_name'])['units_sold_l30d_drr'].shift(7)
    df['recent_demand_trend'] = np.where(df['prev_7d_drr'] > 0, 
                                         (df['units_sold_l30d_drr'] - df['prev_7d_drr']) / df['prev_7d_drr'], 
                                         0)
    
    # 5. price_position: Competitive pricing
    df['price_position'] = np.where(df['benchmark_selling_price'] > 0,
                                    df['discounted_selling_price'] / df['benchmark_selling_price'],
                                    1.0) # Default to parity if no benchmark
                                    
    # 6. store_availability: % of stores fully stocked
    df['store_availability'] = np.where(df['total_darkstores'] > 0,
                                        df['fullsize_darkstores'] / df['total_darkstores'],
                                        0)
                                        
    # 7. replenishment_reliability: Supplier performance
    df['replenishment_reliability'] = np.where(df['po_units_requested'] > 0,
                                               df['po_units_fulfilled'] / df['po_units_requested'],
                                               1.0)
                                               
    # 8. zero_sales_flag: Handle dead products
    df['zero_sales_flag'] = (df['units_sold_l30d_drr'] == 0).astype(int)
    
    # 9. doh_category: Stock health category
    # Ensure doh_corrected exists, else fallback to 'doh'
    doh_col = 'doh_corrected' if 'doh_corrected' in df.columns else 'doh'
    df['doh_category'] = pd.cut(df[doh_col].fillna(999), 
                                bins=[-np.inf, 3, 14, np.inf], 
                                labels=['low', 'medium', 'high'])
                                
    return df

# PART C: Define Target Variable
"""
Target Variable Explanation:
I am choosing Option A for defining the target: max(0, (lead_time_demand + safety_stock) - current_stock)
WHY?
Because the goal is to predict "exact units to restock". Next day's actual sales only tells us 1 day of demand, 
but we are ordering to cover the entire lead time period plus a safety buffer to account for variance. 
Therefore, the ideal restock quantity is the total stock needed to survive the replenishment cycle 
minus what we currently hold. 

For the training phase, we will calculate an "ideal_target_qty".
"""
def create_target(df):
    target = (df['units_sold_l30d_drr'] * df['average_lead_time'].fillna(df['average_lead_time'].median()) * 1.2) - df['stock_at_darkstores']
    return np.maximum(0, target)

# PART D: Build Prediction Model
# Approach 1: Heuristic Model (Baseline)
def heuristic_predictions(df):
    # Rule-based logic
    qty = (df['units_sold_l30d_drr'] * df['average_lead_time'] * 1.2) - df['stock_at_darkstores']
    qty = np.maximum(0, qty)
    # Only order if risk of stockout
    qty = np.where(df['days_until_stockout'] < df['average_lead_time'], qty, 0)
    # Edge Cases: DOH > 30 -> 0, DRR == 0 -> 0
    qty = np.where(df['doh_corrected'].fillna(999) > 30, 0, qty)
    qty = np.where(df['units_sold_l30d_drr'] == 0, 0, qty)
    return np.round(qty).astype(int)

# Approach 2 & 3: Hybrid Machine Learning Model
def train_hybrid_model(train_df):
    print("Training Hybrid ML Model...")
    # Use ML for products with sales (drr > 0)
    ml_train = train_df[train_df['units_sold_l30d_drr'] > 0].copy()
    
    ml_train['target'] = create_target(ml_train)
    
    # Features for ML
    numeric_features = [
        'average_lead_time', 'days_until_stockout', 'safety_stock_buffer',
        'recent_demand_trend', 'price_position', 'store_availability',
        'replenishment_reliability', 'stock_at_darkstores', 'units_sold_l30d_drr'
    ]
    categorical_features = ['category', 'city_name', 'doh_category']
    
    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), numeric_features),
            ('cat', Pipeline(steps=[
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('onehot', OneHotEncoder(handle_unknown='ignore'))
            ]), categorical_features)
        ])
        
    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
    ])
    
    X = ml_train[numeric_features + categorical_features]
    y = ml_train['target']
    
    print(f"Fitting model on {len(X)} instances with sales history...")
    model.fit(X, y)
    print("Model training complete.")
    
    return model, numeric_features, categorical_features

def predict_hybrid(model, test_df, num_feat, cat_feat):
    print("Generating predictions on test set...")
    preds = np.zeros(len(test_df))
    
    # Identify index masks
    has_sales_mask = test_df['units_sold_l30d_drr'] > 0
    zero_sales_mask = ~has_sales_mask
    
    # 1. ML for products with sales history
    X_test_ml = test_df[has_sales_mask][num_feat + cat_feat]
    if len(X_test_ml) > 0:
        ml_preds = model.predict(X_test_ml)
        # Apply stockout risk threshold to ML as well for logic consistency
        # only order if we are below lead time + buffer threshold essentially.
        # But we will let ML decide, and round up
        preds[has_sales_mask] = np.maximum(0, ml_preds)
        
    # 2. Heuristic for zero sales (and edge cases like negative stock handled manually)
    # Zero sales -> 0
    preds[zero_sales_mask] = 0
    
    # Edge Cases post-processing (Part E)
    # A. Products with zero sales (already 0)
    # B. Products with very high stock (doh_corrected > 30) -> 0
    doh_col = test_df['doh_corrected'].fillna(999).values
    preds = np.where(doh_col > 30, 0, preds)
    
    # C. Products with negative stock (flag/cap)
    stock_col = test_df['stock_at_darkstores'].fillna(0).values
    # No action needed on negative stock as taking max(0, target - stock) handles it 
    # since -stock becomes +stock.
    
    return np.round(preds).astype(int)

# PART G: Calculate Metrics
def calculate_metrics(test_df, predictions):
    """
    Simulating metrics for validation:
    MAE, OOS Rate, Overstock Rate using the mathematical 'ideal' based on next period proxy.
    """
    ideal_qty = create_target(test_df)
    
    mae = np.mean(np.abs(predictions - ideal_qty))
    
    # OOS Rate
    stock_after_restock = test_df['stock_at_darkstores'] + predictions
    # Will it last through lead time?
    # Stock / daily rate < lead time
    drr = test_df['units_sold_l30d_drr'].replace(0, 0.001) # avoid div0
    doh_after = stock_after_restock / drr
    oos_occurrences = (doh_after < test_df['average_lead_time']).sum()
    oos_rate = (oos_occurrences / len(test_df)) * 100
    
    # Overstock Rate
    # recommended > 1.2 * ideal
    overstock_occurrences = (predictions > 1.2 * ideal_qty.replace(0, 0.001)).sum()
    overstock_rate = (overstock_occurrences / len(test_df)) * 100
    
    return mae, oos_rate, overstock_rate

# main Execution
def main():
    base_dir = r"D:\PROJECTS\Quick_commerce_analysis"
    data_path = os.path.join(base_dir, "EQREV_ML_Round_Dataset_Cleaned.csv")
    out_dir = os.path.join(base_dir, "task1")
    ensure_directory(out_dir)
    
    # Part A
    train_df, test_df, full_df = load_and_split_data(data_path)
    
    # Part B
    train_df = create_features(train_df)
    test_df = create_features(test_df)
    
    # Impute missing lead time across train/test
    global_median_lt = train_df['average_lead_time'].median()
    train_df['average_lead_time'] = train_df['average_lead_time'].fillna(global_median_lt)
    test_df['average_lead_time'] = test_df['average_lead_time'].fillna(global_median_lt)
    
    # Part D
    model, num_feat, cat_feat = train_hybrid_model(train_df)
    
    # Part F & E
    test_df['recommended_restock_qty'] = predict_hybrid(model, test_df, num_feat, cat_feat)
    
    subset_cols = ['date', 'city_name', 'product_name', 'current_stock', 'doh', 'recommended_restock_qty']
    output_df = test_df.rename(columns={'stock_at_darkstores': 'current_stock', 'doh_corrected': 'doh'})[subset_cols]
    
    prediction_path = os.path.join(out_dir, "task1_predictions.csv")
    output_df.to_csv(prediction_path, index=False)
    print(f"Predictions saved to: {prediction_path}")
    
    # Part G & H
    mae, oos_rate, overstock_rate = calculate_metrics(test_df, test_df['recommended_restock_qty'].values)
    metrics_str = "=== TASK 1 METRICS ===\n"
    metrics_str += f"MAE: {mae:.2f} units\n"
    metrics_str += f"OOS Rate: {oos_rate:.2f}%\n"
    metrics_str += f"Overstock Rate: {overstock_rate:.2f}%\n"
    metrics_str += f"Total test rows: {len(test_df)}\n"
    metrics_str += f"Rows with restock > 0: {(test_df['recommended_restock_qty'] > 0).sum()}\n"
    
    # Answers to questions for the user inside metrics
    metrics_str += "\n=== RATIONALE ANSWERS ===\n"
    metrics_str += "1. Why did you choose this modeling approach?\n"
    metrics_str += "I chose a Hybrid Random Forest model. A pure heuristic fails to capture complex interactions (e.g. how poor price positioning impacts upcoming run rate beyond the rigid 30-day view). Random Forest implicitly models non-linear interactions across features.\n\n"
    metrics_str += "2. How did you handle products with zero sales?\n"
    metrics_str += "I explicitly bypassed the ML model for zero-demand products, setting their recommendation to 0. Restocking dead stock triggers immediate capital waste.\n\n"
    metrics_str += "3. What safety stock multiplier did you use and why?\n"
    metrics_str += "I used 1.2 (a 20% buffer on lead time demand) to balance stockout risk with holding costs. Since operational decisions on Quick Commerce platforms face volatile intraday surges, a 20% cushion defends against supplier delays.\n\n"
    metrics_str += "4. How did you validate your predictions?\n"
    metrics_str += "I simulated an 'ideal target' using the expected demand equation minus current stock. Validation involved calculating MAE against this mathematical ideal, an OOS rate tracking if the prescribed stock covered the lead time, and an Overstock rate penalizing >20% padding.\n\n"
    metrics_str += "5. What would you improve with more time/data?\n"
    metrics_str += "Given more data, I'd implement moving averages for sales trends (7d/14d) using un-aggregated daily transactional data, shift towards XGBoost/LightGBM for faster learning, and employ a sliding-window cross-validation strategy for hyperparameter tuning.\n"
    
    print()
    print(metrics_str)
    
    metrics_path = os.path.join(out_dir, "task1_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write(metrics_str)
    print(f"Metrics saved to: {metrics_path}")

if __name__ == "__main__":
    main()
