import os
import sys
import pandas as pd
import numpy as np

def ensure_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

# PART A & B: Rule-Based Classifier
def classify_action(row):
    """
    Assign action_flag, suggested_action, reason, priority based on business rules
    """
    actions = []
    
    # Fill NA values to avoid runtime issues
    doh = row['doh_corrected'] if pd.notna(row['doh_corrected']) else 999
    lt = row.get('average_lead_time', row['average_lead_time'])
    drr = row['units_sold_l30d_drr']
    stock = row['stock_at_darkstores']
    
    # Rule 1: Stockout Risk
    if drr > 0 and stock > 0 and pd.notna(lt) and doh < lt:
        actions.append({
            'action_flag': 'STOCKOUT_RISK',
            'suggested_action': 'Restock Urgently',
            'reason': f"Only {doh:.1f} days of stock left, lead time is {lt:.1f} days",
            'priority': 'High'
        })
    elif stock == 0 and drr > 0:
        actions.append({
            'action_flag': 'STOCKOUT_RISK',
            'suggested_action': 'Restock Urgently',
            'reason': "Currently out of stock but has recent demand",
            'priority': 'High'
        })
    
    # Rule 2: Overstock Warning
    if doh > 30 and drr > 0 and stock > 0 and doh != 999:
        actions.append({
            'action_flag': 'OVERSTOCK',
            'suggested_action': 'Reduce Inventory',
            'reason': f"{doh:.1f} days of stock - capital locked up",
            'priority': 'Medium'
        })
    
    # Rule 3: Price Competitiveness
    benchmark = row['benchmark_selling_price']
    discount = row['discounted_selling_price']
    if pd.notna(benchmark) and benchmark > 0 and pd.notna(discount):
        price_ratio = discount / benchmark
        if price_ratio > 1.10:  # 10% above competitor
            actions.append({
                'action_flag': 'PRICE_ALERT',
                'suggested_action': 'Check Pricing',
                'reason': f"Price is {(price_ratio-1)*100:.0f}% above competitor",
                'priority': 'Medium'
            })
        elif price_ratio < 0.90:  # 10% below competitor
            actions.append({
                'action_flag': 'PRICE_OPPORTUNITY',
                'suggested_action': 'Consider Price Increase',
                'reason': f"Price is {(1-price_ratio)*100:.0f}% below competitor - margin opportunity",
                'priority': 'Low'
            })
    
    # Rule 4: Rating Issues
    rating = row['rating_stars']
    if pd.isna(rating) or rating < 3.5:
        reason_str = f"Rating: {rating}" if pd.notna(rating) else "Missing"
        actions.append({
            'action_flag': 'RATING_ISSUE',
            'suggested_action': 'Investigate Quality',
            'reason': reason_str,
            'priority': 'Medium'
        })
    
    # Rule 5: Zero Sales with Stock
    if drr == 0 and stock > 0:
        actions.append({
            'action_flag': 'ZERO_SALES',
            'suggested_action': 'Review Demand',
            'reason': f"No sales with {stock} units in stock",
            'priority': 'Low'
        })
    
    # Rule 6: Replenishment Issues
    req = row['po_units_requested']
    expired = row['po_units_expired']
    if pd.notna(req) and req > 0 and pd.notna(expired):
        expired_rate = expired / req
        if expired_rate > 0.20:
            actions.append({
                'action_flag': 'REPLENISHMENT_FAILURE',
                'suggested_action': 'Check Supplier',
                'reason': f"{(expired_rate*100):.0f}% of orders expired",
                'priority': 'High'
            })
            
    # Rule 7: Stock Recovery
    prev_stock = row.get('prev_stock', np.nan)
    if pd.notna(prev_stock) and prev_stock == 0 and stock > 0:
        actions.append({
            'action_flag': 'STOCK_RECOVERY',
            'suggested_action': 'Update Availability Status',
            'reason': "Product recently out of stock but now available",
            'priority': 'Low'
        })
    
    return actions

# PART C: Prioritize Multiple Actions
def prioritize_actions(actions_list):
    """
    If multiple actions for same product, keep highest priority
    """
    if not actions_list:
        return None
        
    priority_order = {'High': 3, 'Medium': 2, 'Low': 1}
    # Using python's max function combined with a sort preference for breaking ties
    return max(actions_list, key=lambda x: priority_order[x['priority']])

def main():
    base_dir = r"D:\PROJECTS\Quick_commerce_analysis"
    data_path = os.path.join(base_dir, "EQREV_ML_Round_Dataset_Cleaned.csv")
    out_dir = os.path.join(base_dir, "task2")
    ensure_directory(out_dir)
    
    print("Loading cleaned dataset...")
    df = pd.read_csv(data_path, low_memory=False)
    
    # Convert date to datetime
    df['date'] = pd.to_datetime(df['date'])
    
    print("Computing Lookback features (Stock Recovery)...")
    # Sort to compute previous stock day by day
    df = df.sort_values(by=['city_name', 'product_name', 'date'])
    df['prev_stock'] = df.groupby(['city_name', 'product_name'])['stock_at_darkstores'].shift(1)
    
    # Backfill missing average_lead_time since it's critical
    lt_median = df['average_lead_time'].median()
    df['average_lead_time'] = df['average_lead_time'].fillna(lt_median)
    
    print("Filtering test period (Oct 18-31)...")
    test_mask = (df['date'] >= '2025-10-18') & (df['date'] <= '2025-10-31')
    test_df = df[test_mask].copy()
    
    print(f"Total test rows: {len(test_df)}")
    
    # PART D: Generate Action List
    print("Applying action classification rules...")
    action_records = []
    
    for _, row in test_df.iterrows():
        # Classify all flags
        all_actions = classify_action(row)
        
        # Pick highest priority
        primary_action = prioritize_actions(all_actions)
        
        if primary_action:
            action_records.append({
                'date': row['date'].strftime('%Y-%m-%d'),
                'city_name': row['city_name'],
                'product_name': row['product_name'],
                'action_flag': primary_action['action_flag'],
                'suggested_action': primary_action['suggested_action'],
                'reason': primary_action['reason'],
                'priority': primary_action['priority']
            })

    action_df = pd.DataFrame(action_records)
    
    # PART E: Calculate Metrics
    action_counts = action_df['action_flag'].value_counts() if not action_df.empty else pd.Series()
    priority_counts = action_df['priority'].value_counts() if not action_df.empty else pd.Series()
    
    total_rows = len(test_df)
    rows_with_actions = len(action_df)
    
    # Creating Metrics Report
    metrics_report = f"=== TASK 2 METRICS ===\n"
    metrics_report += f"Total test rows processed: {total_rows:,}\n"
    pct_action = (rows_with_actions / total_rows) * 100 if total_rows > 0 else 0
    metrics_report += f"Rows with actions flagged: {rows_with_actions:,} ({pct_action:.1f}%)\n"
    metrics_report += f"Rows with no action needed: {total_rows - rows_with_actions:,} ({100 - pct_action:.1f}%)\n\n"
    
    metrics_report += "=== ACTION BREAKDOWN ===\n"
    for flag, count in action_counts.items():
        pct = (count / total_rows) * 100
        metrics_report += f"{flag}: {count:,} rows ({pct:.1f}%)\n"
        
    metrics_report += "\n=== PRIORITY BREAKDOWN ===\n"
    for prio in sorted(['High', 'Medium', 'Low'], key=lambda x: ['High', 'Medium', 'Low'].index(x)):
        count = priority_counts.get(prio, 0)
        pct = (count / total_rows) * 100
        metrics_report += f"{prio}: {count:,} rows ({pct:.1f}%)\n"

    # PART F: Explain Each Rule and Threshold
    metrics_report += "\n=== RULES AND THRESHOLDS ===\n"
    
    metrics_report += "1. STOCKOUT_RISK: DOH < lead_time OR Stock=0 with DRR>0\n"
    metrics_report += "   - Why: If stock runs out before next delivery, we lose sales immediately (High Priority).\n"
    metrics_report += "   - Threshold: DOH < average_lead_time\n\n"
    
    metrics_report += "2. OVERSTOCK: DOH > 30 days\n"
    metrics_report += "   - Why: Holding more than a month of inventory ties up capital unnecessarily and incurs operational bloat.\n"
    metrics_report += "   - Threshold: 30 days (Standard bounds for high-velocity quick commerce warehouses).\n\n"
    
    metrics_report += "3. PRICE_ALERT / PRICE_OPPORTUNITY: Price > 110% or < 90% vs benchmark\n"
    metrics_report += "   - Why: Pricing higher than benchmarks loses carts; under-pricing gives away margin.\n"
    metrics_report += "   - Threshold: 10% bounds selected because minor variations are ignored, but significant offsets require check.\n\n"

    metrics_report += "4. RATING_ISSUE: < 3.5 stars or Missing\n"
    metrics_report += "   - Why: In darkstores, reputation heavily impacts conversion at display. Low ratings need investigation.\n"
    metrics_report += "   - Threshold: 3.5 is the generic 'below-average' line for most e-commerce platforms.\n\n"
    
    metrics_report += "5. ZERO_SALES: 0 DRR but stock > 0\n"
    metrics_report += "   - Why: Wasted real estate in cutsize darkstores for products moving 0 units over 30 days.\n"
    metrics_report += "   - Threshold: Daily Run Rate == 0\n\n"
    
    metrics_report += "6. REPLENISHMENT_FAILURE: Expired orders rate > 20%\n"
    metrics_report += "   - Why: Brand managers need to resolve delays upstream immediately context switching.\n"
    metrics_report += "   - Threshold: 20% indicates significant supply chain bottlenecks, beyond ordinary spillage.\n\n"
    
    metrics_report += "7. STOCK_RECOVERY: prev_stock == 0 array, current stock > 0\n"
    metrics_report += "   - Why: Brand managers should resume promotions or confirm app availability reflects warehouse.\n"
    metrics_report += "   - Threshold: 0->Positive exact transition.\n\n"
    
    metrics_report += "=== QUESTIONS & ANSWERS ===\n"
    metrics_report += "Why did you choose these specific action types?\n"
    metrics_report += "- They comprehensively cover quick-commerce vectors: Stock, Capital, Logistics, Pricing, and Product Quality.\n\n"
    metrics_report += "How did you determine the thresholds?\n"
    metrics_report += "- Based on general e-commerce business domains (30 day overstock, 3.5 star bounds, exact lead-time bounds).\n\n"
    metrics_report += "What business logic guided your priority assignment?\n"
    metrics_report += "- 'High' represents direct revenue hits (stockouts or failed POs).\n"
    metrics_report += "- 'Medium' handles capital inefficiency and perception threats (overstocks/ratings).\n"
    metrics_report += "- 'Low' covers dead stock and opportunity optimizations.\n\n"
    metrics_report += "How would you validate these actions with a real brand manager?\n"
    metrics_report += "- Do A/B testing on alerts usage, tracking how many flagged actions transition to 'Resolved' and if they match subjective intuitions.\n\n"
    metrics_report += "What would you add with more data/time?\n"
    metrics_report += "- NLP summarizations of user reviews for Rating Issues and predicting cannibalization probability if raising Price.\n"
    
    print(metrics_report)
    
    # PART G: Save Output
    actions_csv_path = os.path.join(out_dir, "task2_actions.csv")
    action_df.to_csv(actions_csv_path, index=False)
    print(f"Actions saved to: {actions_csv_path}")
    
    metrics_csv_path = os.path.join(out_dir, "task2_metrics.txt")
    with open(metrics_csv_path, 'w') as f:
        f.write(metrics_report)
    print(f"Metrics saved to: {metrics_csv_path}")

if __name__ == "__main__":
    main()
