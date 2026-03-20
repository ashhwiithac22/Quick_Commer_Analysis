import pandas as pd
import numpy as np

file_path = r"D:\PROJECTS\Quick_commerce_analysis\EQREV_ML_Round_Dataset.csv"
print(f"Loading {file_path}...")
df = pd.read_csv(file_path, low_memory=False)

print(f"\nDataset Shape: {df.shape}")

print("\n--- 1. NULL VALUE ANALYSIS ---")
null_counts = df.isnull().sum()
null_cols = null_counts[null_counts > 0]
null_pct = (null_cols / len(df)) * 100

if len(null_cols) > 0:
    print(f"Found {len(null_cols)} columns with null values.")
    print("Showing top 50 columns with highest % null:")
    for col, pct in null_pct.sort_values(ascending=False).head(50).items():
        print(f"- {col}: {pct:.2f}% null ({null_cols[col]} rows)")
else:
    print("No null values found in any columns.")

print("\n--- 2. DUPLICATE ROW ANALYSIS ---")
dup_count = df.duplicated().sum()
print(f"Total duplicate rows: {dup_count}")

print("\n--- 3. LOGICAL CONSISTENCY CHECKS ---")
numeric_cols = ['total_orders', 'total_final_revenue', 'units_sold_l30d_drr', 'total_stock', 'stock_at_darkstores', 'stock_at_warehouses']
for col in numeric_cols:
    if col in df.columns:
        neg_count = (pd.to_numeric(df[col], errors='coerce') < 0).sum()
        if neg_count > 0:
            print(f"- [!] Negative values in {col}: {neg_count} rows")
    else:
        print(f"Column '{col}' not found.")

if 'doh' in df.columns and 'total_stock' in df.columns and 'units_sold_l30d_drr' in df.columns:
    neg_doh = (pd.to_numeric(df['doh'], errors='coerce') < 0).sum()
    if neg_doh > 0:
        print(f"- [!] Negative DOH: {neg_doh} rows")
    
    # doh vs (total_stock / units_sold_l30d_drr)
    doh_num = pd.to_numeric(df['doh'], errors='coerce')
    stock_num = pd.to_numeric(df['total_stock'], errors='coerce')
    drr_num = pd.to_numeric(df['units_sold_l30d_drr'], errors='coerce')
    
    expected_doh = stock_num / drr_num.replace(0, np.nan)
    doh_diff = abs(doh_num - expected_doh)
    inconsistent_doh = (doh_diff > 2).sum() # tolerance of 2 days
    print(f"- Inconsistent DOH vs Stock/DRR (diff > 2): {inconsistent_doh} rows")
else:
    print("Missing columns required for DOH checks.")

po_comps1 = ['po_units_fulfilled', 'po_units_open', 'po_units_expired']
if all(c in df.columns for c in po_comps1) and 'po_units_requested' in df.columns:
    po_sum1 = df[po_comps1].apply(pd.to_numeric, errors='coerce').sum(axis=1)
    requested = pd.to_numeric(df['po_units_requested'], errors='coerce')
    diff = abs(po_sum1 - requested)
    inconsistencies = (diff > 0.1).sum()
    print(f"- Inconsistent PO Units (fulfilled+open+expired != requested): {inconsistencies} rows")
elif not 'po_units_requested' in df.columns:
    print("Missing po_units_requested column")

po_comps2 = ['fulfilled_pos', 'open_pos', 'expired_pos']
if all(c in df.columns for c in po_comps2) and 'total_pos' in df.columns:
    po_sum2 = df[po_comps2].apply(pd.to_numeric, errors='coerce').sum(axis=1)
    total_pos = pd.to_numeric(df['total_pos'], errors='coerce')
    diff2 = abs(po_sum2 - total_pos)
    inconsistencies2 = (diff2 > 0.1).sum()
    print(f"- Inconsistent PO counts (fulfilled+open+expired != total): {inconsistencies2} rows")

ds_comps = ['fullsize_darkstores', 'cutsize_darkstores', 'OOS_darkstores', 'inactive_darkstores']
if all(c in df.columns for c in ds_comps) and 'total_darkstores' in df.columns:
    ds_sum = df[ds_comps].apply(pd.to_numeric, errors='coerce').sum(axis=1)
    tot_ds = pd.to_numeric(df['total_darkstores'], errors='coerce')
    diff3 = abs(ds_sum - tot_ds)
    inconsistencies3 = (diff3 > 0.1).sum()
    print(f"- Inconsistent Darkstore counts: {inconsistencies3} rows")

cat_cols = ['city_name', 'product_name', 'category', 'sub_category', 'product_type', 'rating_stars']
print("\nCategorical columns consistency:")
for col in cat_cols:
    if col in df.columns:
        unique_vals = df[col].nunique()
        print(f"- '{col}' has {unique_vals} unique values.")
        if unique_vals < 20:
             print(f"  Values in {col}: {df[col].dropna().unique().tolist()}")

print("\n--- 4. COLUMN VERIFICATION ---")
num_cols = df.select_dtypes(include=[np.number]).columns
obj_cols = df.select_dtypes(include=['object']).columns
print(f"Numeric columns: {len(num_cols)}")
print(f"Object/String columns: {len(obj_cols)}")
other_count = len(df.columns) - len(num_cols) - len(obj_cols)
print(f"Other types: {other_count}")

suspicious_cols = [c for c in df.columns if 'unnamed' in str(c).lower() or str(c).strip() == '']
if suspicious_cols:
    print(f"Suspicious column names (e.g. Unnamed) found: {len(suspicious_cols)} columns")
    if len(suspicious_cols) < 20:
         print(f"  {suspicious_cols}")
    else:
         print(f"  First 20: {suspicious_cols[:20]}")
         
# check if "Unnamed" columns are completely empty or have data
if suspicious_cols:
    data_in_suspicious = df[suspicious_cols].notnull().sum().sum()
    print(f"Total non-null values in suspicious columns: {data_in_suspicious}")
