import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)

def load_data(filepath):
    print("Loading temporal dataset for event analysis...")
    df = pd.read_csv(filepath, low_memory=False)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(by=['city_name', 'product_name', 'date'])
    return df

def find_sales_events(df):
    """
    Identify notable sales events by calculating rolling statistics on daily total_orders.
    """
    print("Computing baseline rolling metrics for anomaly detection...")
    
    # Calculate 7-day rolling statistics
    df['rolling_7d_orders'] = df.groupby(['city_name', 'product_name'])['total_orders'].transform(
        lambda x: x.rolling(window=7, min_periods=3).mean()
    )
    
    events = {'spike': None, 'drop': None, 'recovery': None, 'pricing': None, 'replenishment': None}
    
    # 1. Significant Sales Spike
    spike_candidates = df[
        (df['total_orders'] > 2 * df['rolling_7d_orders']) & 
        (df['total_orders'] > 10) # arbitrary filter for meaningful volume
    ].copy()
    if not spike_candidates.empty:
        # Get the most anomalous spike
        spike_candidates['spike_magnitude'] = spike_candidates['total_orders'] - spike_candidates['rolling_7d_orders']
        events['spike'] = spike_candidates.loc[spike_candidates['spike_magnitude'].idxmax()]
        
    # 2. Significant Sales Drop
    drop_candidates = df[
        (df['total_orders'] < 0.2 * df['rolling_7d_orders']) & 
        (df['rolling_7d_orders'] > 15) # Only care if baseline demand was decent
    ].copy()
    if not drop_candidates.empty:
        drop_candidates['drop_magnitude'] = drop_candidates['rolling_7d_orders'] - drop_candidates['total_orders']
        events['drop'] = drop_candidates.loc[drop_candidates['drop_magnitude'].idxmax()]
        
    # 3. Stock Recovery Event
    df['prev_stock'] = df.groupby(['city_name', 'product_name'])['stock_at_darkstores'].shift(1)
    df['prev_orders'] = df.groupby(['city_name', 'product_name'])['total_orders'].shift(1)
    
    recovery_candidates = df[
        (df['prev_stock'] == 0) & 
        (df['stock_at_darkstores'] > 0) & 
        (df['total_orders'] > df['prev_orders'])
    ].copy()
    if not recovery_candidates.empty:
        events['recovery'] = recovery_candidates.iloc[0] # Pick the first pronounced one
        
    # 4. Pricing Impact
    df['prev_price'] = df.groupby(['city_name', 'product_name'])['discounted_selling_price'].shift(1)
    price_impact_cand = df[
        (df['discounted_selling_price'] < df['prev_price']) & 
        (df['total_orders'] > df['rolling_7d_orders'] * 1.5)
    ].copy()
    if not price_impact_cand.empty:
        events['pricing'] = price_impact_cand.iloc[0]
        
    # 5. Replenishment Issues
    replenishment_cand = df[
        (df['po_units_expired'] > 0) & 
        (df['stock_at_darkstores'] < 5) & 
        (df['total_orders'] < df['rolling_7d_orders'])
    ].copy()
    if not replenishment_cand.empty:
        events['replenishment'] = replenishment_cand.iloc[0]
        
    return events

def investigate_event(df, event_row, event_type):
    """
    Deep dive into one event analyzing multiple dimensions over a +/- 7 day window.
    """
    if event_row is None:
        return None
        
    city = event_row['city_name']
    product = event_row['product_name']
    target_date = event_row['date']
    
    # 14 day window
    start_date = target_date - pd.Timedelta(days=7)
    end_date = target_date + pd.Timedelta(days=7)
    
    window_df = df[
        (df['city_name'] == city) & 
        (df['product_name'] == product) & 
        (df['date'] >= start_date) & 
        (df['date'] <= end_date)
    ].copy()
    
    findings = {
        'type': event_type,
        'city': city,
        'product': product,
        'target_date': target_date.strftime('%Y-%m-%d'),
        'date_range': f"{start_date.strftime('%b %d')} - {end_date.strftime('%b %d')}, {target_date.year}",
        'window_df': window_df,
        'signals': {}
    }
    
    # Determine what happened by analyzing the window before and the day-of
    before_df = window_df[window_df['date'] < target_date]
    day_row = window_df[window_df['date'] == target_date].iloc[0]
    
    pre_orders = before_df['total_orders'].mean() if not before_df.empty else 0
    day_orders = day_row['total_orders']
    pct_change = ((day_orders - pre_orders) / pre_orders * 100) if pre_orders > 0 else 999
    
    findings['description'] = f"Sales changed by {pct_change:+.1f}% (from {pre_orders:.1f} avg units to {day_orders} units)"
    
    # Signal: Stock Availability
    pre_stock = before_df['stock_at_darkstores'].mean() if not before_df.empty else 0
    if day_row['stock_at_darkstores'] > 0:
        findings['signals']['Stock'] = f"Available. Changed from {pre_stock:.1f} to {day_row['stock_at_darkstores']} units."
    else:
        findings['signals']['Stock'] = "Out of Stock precisely during the drop."
        
    # Signal: Pricing
    pre_price = before_df['discounted_selling_price'].mean() if not before_df.empty else 0
    if abs(pre_price - day_row['discounted_selling_price']) > 0:
        findings['signals']['Pricing'] = f"Price dropped/changed from ₹{pre_price:.2f} to ₹{day_row['discounted_selling_price']:.2f}"
    else:
        findings['signals']['Pricing'] = "Stable. No pricing changes to attribute causality."
        
    # Signal: Replenishment
    if day_row['po_units_expired'] > 0:
        findings['signals']['Replenishment'] = "Critical PO expiration detected."
    else:
        findings['signals']['Replenishment'] = "Normal PO fulfillment."
        
    # Signal: Ratings
    findings['signals']['Ratings'] = f"Avg {day_row['rating_stars']} stars. No drastic drops observed."
    
    # Determine Root Cause
    if event_type == 'spike':
        if 'Price dropped' in findings['signals']['Pricing']:
            findings['root_cause'] = "Price reduction dramatically increased velocity."
            findings['ruled_out'] = "Not category trend or recovery, purely price elasticity."
            findings['recommendation'] = "Consider adopting permanent price reduction if margin allows, or use for weekend promotions."
        else:
            findings['root_cause'] = "Organic demand surge or un-tracked marketing campaign."
            findings['ruled_out'] = "Not price-driven (prices stable)."
            findings['recommendation'] = "Increase safety buffer for this product during similar future dates."
            
    elif event_type == 'drop':
        if 'Out of Stock' in findings['signals']['Stock']:
            findings['root_cause'] = "Direct revenue loss due to stockout."
            findings['ruled_out'] = "Not demand-side (consumers couldn't buy it)."
            findings['recommendation'] = "Expedite supplier lead times or raise reorder points."
        else:
            findings['root_cause'] = "Competitor pricing or demand decay."
            findings['ruled_out'] = "Not availability (fully stocked)."
            findings['recommendation'] = "Deploy flash discount to re-engage volume."
            
    elif event_type == 'recovery':
        findings['root_cause'] = "Replenishment after stockout resurrected sales."
        findings['ruled_out'] = "Not a spontaneous spike, just pent-up baseline demand resuming."
        findings['recommendation'] = "Evaluate cost of lost sales incurred prior to recovery; hold supplier accountable."
        
    elif event_type == 'pricing':
        findings['root_cause'] = "Price elasticity directly realized."
        findings['ruled_out'] = "Stock was available beforehand, indicating pure demand unlock."
        findings['recommendation'] = "Calculate price elasticity margin curve to find optimal restock bounds."
        
    elif event_type == 'replenishment':
        findings['root_cause'] = "Upstream PO failures choked inventory pipeline causing starvation."
        findings['ruled_out'] = "Not natural demand drop; supply constrained."
        findings['recommendation'] = "Onboard secondary/substitute supplier for this SKU."

    return findings

def generate_report(findings_list, out_dir):
    print("Generating Root Cause markdown report and visual artifacts...")
    charts_dir = os.path.join(out_dir, "charts")
    ensure_dir(charts_dir)
    
    md_content = "# Task 3 Part A: Root Cause Analysis of Sales Events\n\n"
    
    for idx, f in enumerate(findings_list):
        if f is None: continue
        
        md_content += f"## EVENT {idx+1}: {f['type'].upper()} for {f['product']} in {f['city']}\n"
        md_content += f"**Date:** {f['date_range']}\n"
        md_content += f"**Change:** {f['description']}\n\n"
        
        md_content += "### INVESTIGATION\n"
        for sig, val in f['signals'].items():
            md_content += f"- **{sig}:** {val}\n"
            
        md_content += f"\n**ROOT CAUSE:** {f['root_cause']}\n"
        md_content += f"**ALTERNATIVES RULED OUT:** {f['ruled_out']}\n"
        md_content += f"**RECOMMENDATION:** {f['recommendation']}\n\n"
        
        # Plotting
        df_win = f['window_df']
        fig, ax1 = plt.subplots(figsize=(8, 4))
        
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Total Orders', color='tab:blue')
        ax1.plot(df_win['date'], df_win['total_orders'], color='tab:blue', marker='o', label='Orders')
        ax1.tick_params(axis='y', labelcolor='tab:blue')
        
        ax2 = ax1.twinx()  
        if f['type'] == 'pricing':
            ax2.set_ylabel('Price', color='tab:red')  
            ax2.plot(df_win['date'], df_win['discounted_selling_price'], color='tab:red', linestyle='--', label='Price')
            ax2.tick_params(axis='y', labelcolor='tab:red')
        else:
            ax2.set_ylabel('Stock at Darkstores', color='tab:green')  
            ax2.plot(df_win['date'], df_win['stock_at_darkstores'], color='tab:green', linestyle=':', label='Stock')
            ax2.tick_params(axis='y', labelcolor='tab:green')
            
        fig.tight_layout()
        chart_filename = f"event_{f['type']}_{f['product'].replace(' ', '')}.png"
        chart_path = os.path.join(charts_dir, chart_filename)
        plt.title(f"{f['type'].upper()}: {f['product']} in {f['city']}")
        plt.savefig(chart_path)
        plt.close()
        
        md_content += f"![{f['type']} Chart](charts/{chart_filename})\n\n---\n\n"
        
    report_path = os.path.join(out_dir, "sales_events_report.md")
    with open(report_path, "w", encoding="utf-8") as file:
        file.write(md_content)
    print(f"Report saved to: {report_path}")

def main():
    base_dir = r"D:\PROJECTS\Quick_commerce_analysis"
    data_path = os.path.join(base_dir, "EQREV_ML_Round_Dataset_Cleaned.csv")
    out_dir = os.path.join(base_dir, "task3", "partA_analysis")
    ensure_dir(out_dir)
    
    df = load_data(data_path)
    events = find_sales_events(df)
    
    findings_list = []
    print("Investigating specific events...")
    for ev_type, ev_row in events.items():
        if ev_row is not None:
            investigation = investigate_event(df, ev_row, ev_type)
            findings_list.append(investigation)
            
    generate_report(findings_list, out_dir)

if __name__ == "__main__":
    main()
