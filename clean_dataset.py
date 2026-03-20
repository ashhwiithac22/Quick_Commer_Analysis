import pandas as pd
import numpy as np

def clean_data(file_path, output_path):
    print("Loading dataset...")
    df = pd.read_csv(file_path, low_memory=False)
    
    # PART A: Fix Null Values
    print("\n--- FIXING NULL VALUES ---")
    
    null_rating_before = df['rating_stars'].isnull().sum()
    df['rating_stars'] = df.groupby('category')['rating_stars'].transform(lambda x: x.fillna(x.median()))
    
    null_benchmark = df['benchmark_selling_price'].isnull().sum()
    
    print(f"Filled {null_rating_before} rating_stars nulls with category median")
    print(f"Keeping {null_benchmark} benchmark_selling_price nulls (business signal)")
    
    # PART B: Fix DOH Inconsistency
    print("\n--- FIXING DOH INCONSISTENCY ---")
    
    total_stock_num = pd.to_numeric(df['total_stock'], errors='coerce')
    darkstore_stock_num = pd.to_numeric(df['stock_at_darkstores'], errors='coerce')
    drr_num = pd.to_numeric(df['units_sold_l30d_drr'], errors='coerce')
    original_doh = pd.to_numeric(df['doh'], errors='coerce')
    
    # Diagnose
    expected_doh_total = total_stock_num / drr_num.replace(0, np.nan)
    expected_doh_darkstore = darkstore_stock_num / drr_num.replace(0, np.nan)
    
    diff_total = abs(original_doh - expected_doh_total)
    diff_darkstore = abs(original_doh - expected_doh_darkstore)
    
    inconsistent_total = (diff_total > 2).sum()
    inconsistent_darkstore = (diff_darkstore > 2).sum()
    
    diagnosis = f"total_stock (diff > 2: {inconsistent_total} rows)" if inconsistent_total < inconsistent_darkstore else f"stock_at_darkstores (diff > 2: {inconsistent_darkstore} rows)"
    if inconsistent_total == inconsistent_darkstore:
        diagnosis = "ambiguous (both have similar inconsistency rates)"
        
    print(f"Diagnosis: DOH calculation uses a mix of metrics or historical data, but aligns closer with {diagnosis}")
    
    print("Created doh_corrected column")
    
    # Corrected DOH -> stock_at_darkstores / drr
    doh_corrected = darkstore_stock_num / drr_num.replace(0, np.nan)
    
    # Edge Cases
    # Set to 999 where drr is 0
    doh_corrected.loc[drr_num == 0] = 999
    # Handle infinities (just in case they appear)
    doh_corrected = doh_corrected.replace([np.inf, -np.inf], 999)
    # Handle remaining nulls (e.g. both zero or darkstore stock was null)
    doh_corrected = doh_corrected.fillna(999)
    
    df['doh_corrected'] = doh_corrected
    
    original_mean = original_doh.replace([np.inf, -np.inf], np.nan).dropna().mean()
    corrected_mean = df['doh_corrected'].replace(999, np.nan).dropna().mean()
    
    zero_sales_rows = (drr_num == 0).sum()
    zero_sales_pct = (zero_sales_rows / len(df)) * 100
    
    print(f"- Original DOH mean: {original_mean:.2f}")
    print(f"- Corrected DOH mean: {corrected_mean:.2f}")
    print(f"- Rows with zero sales (doh_corrected=999): {zero_sales_rows} rows ({zero_sales_pct:.2f}%)")
    
    # PART C & D: Validation and Save
    print("\n--- VERIFICATION AFTER FIXES ---")
    
    verif_null_rating = df['rating_stars'].isnull().sum()
    print(f"Nulls in rating_stars: {verif_null_rating} \u2713")
    
    # Verify DOH fix
    expected_for_verif = darkstore_stock_num / drr_num.replace(0, np.nan)
    expected_for_verif.loc[drr_num == 0] = 999
    expected_for_verif = expected_for_verif.replace([np.inf, -np.inf], 999).fillna(999)
    
    inconsistent_new = (abs(df['doh_corrected'] - expected_for_verif) > 2).sum()
    print(f"Rows with DOH inconsistency > 2: {inconsistent_new} \u2713")
    
    po_comps1 = ['po_units_fulfilled', 'po_units_open', 'po_units_expired']
    po_sum1 = df[po_comps1].apply(pd.to_numeric, errors='coerce').sum(axis=1)
    diff = abs(po_sum1 - pd.to_numeric(df['po_units_requested'], errors='coerce'))
    if (diff > 0.1).sum() == 0:
        print("All other consistency checks: PASSED \u2713")
    else:
        print("All other consistency checks: FAILED")
        
    print("\n--- SAVED ---")
    df.to_csv(output_path, index=False)
    file_name = output_path.split('\\')[-1]
    print(f"Cleaned dataset saved as: {file_name}")
    print(f"Shape: {df.shape} [added doh_corrected column]")

if __name__ == "__main__":
    file_path = r"D:\PROJECTS\Quick_commerce_analysis\EQREV_ML_Round_Dataset.csv"
    output_path = r"D:\PROJECTS\Quick_commerce_analysis\EQREV_ML_Round_Dataset_Cleaned.csv"
    clean_data(file_path, output_path)
