import pandas as pd
import numpy as np
import os
import random
from datetime import datetime, timedelta

# Ensure output directory exists
os.makedirs('backend/data', exist_ok=True)

# Configuration
num_sales_rows = 500
num_transaction_rows = 500
date_start = datetime(2026, 1, 1)
num_unique_users = 50

# Products and Categories with realistic base prices (in OMR)
products_config = {
    'Meat': [('P101', 4.500), ('P102', 3.200)],
    'Frozen Food': [('P201', 2.100), ('P202', 1.850)],
    'Rice & Grains': [('P301', 5.500), ('P302', 1.200)],
    'Dairy': [('P401', 0.950), ('P402', 1.400)],
    'Electronics': [('P501', 120.000), ('P502', 45.000)],
    'Stationery': [('P601', 0.500), ('P602', 2.500)],
    'Groceries': [('P701', 0.800), ('P702', 3.100)],
    'Fruits': [('P801', 0.650), ('P802', 1.100)],
    'Personal Care': [('P901', 2.400), ('P902', 1.900)],
    'Vegetables': [('P1001', 0.400), ('P1002', 0.600)]
}

# 1. Generate Sales Data
sales_rows = []
categories = list(products_config.keys())

for i in range(num_sales_rows):
    date = date_start + timedelta(days=np.random.randint(0, 120))
    cat = random.choice(categories)
    
    # Correctly selecting from list of tuples
    prod_list = products_config[cat]
    prod_info = prod_list[random.randint(0, len(prod_list) - 1)]
    p_id, orig_price = prod_info[0], prod_info[1]
    
    # Discount logic
    discount_pct = 0
    if np.random.random() > 0.6: # 40% chance of promotion
        discount_pct = random.choice([5, 10, 15, 20, 25])
    
    disc_price = round(orig_price * (1 - (discount_pct / 100)), 3)
    margin = round(np.random.uniform(0.10, 0.35), 2)
    
    # Quantity sold logic
    day_name = date.strftime('%A')
    is_weekend = 1 if day_name in ['Friday', 'Saturday'] else 0
    
    base_qty = 5 if cat in ['Meat', 'Frozen Food', 'Dairy', 'Vegetables', 'Fruits'] else 2
    if cat == 'Electronics': base_qty = 0.5
    
    qty = int(np.random.poisson(base_qty) + (discount_pct / 5) + (is_weekend * 3))
    qty = max(1, qty)
    
    sales_rows.append([date.strftime('%Y-%m-%d'), p_id, cat, orig_price, disc_price, discount_pct, margin, qty, day_name, is_weekend])

df_sales = pd.DataFrame(sales_rows, columns=['date', 'product_id', 'category', 'original_price', 'discount_price', 'discount_percent', 'profit_margin', 'quantity_sold', 'day_of_week', 'is_weekend'])
df_sales.to_csv('backend/data/sales_data.csv', index=False)

# 2. Generate Transactions Data
price_lookup = df_sales.set_index(['date', 'product_id'])['discount_price'].to_dict()

# Assign user preferences
user_ids = [f'U{str(i).zfill(3)}' for i in range(1, num_unique_users + 1)]
user_prefs = {uid: random.sample(categories, 3) for uid in user_ids}

transaction_rows = []
for i in range(1, num_transaction_rows + 1):
    u_id = random.choice(user_ids)
    
    # Pick product based on user preference or random
    if np.random.random() < 0.7:
        cat = random.choice(user_prefs[u_id])
    else:
        cat = random.choice(categories)
        
    prod_list = products_config[cat]
    prod_info = prod_list[random.randint(0, len(prod_list) - 1)]
    p_id = prod_info[0]
    
    # Ensure the date exists in sales_data for this product to keep logic consistent
    available_dates = df_sales[df_sales['product_id'] == p_id]['date'].unique()
    sample_date = random.choice(available_dates)
    
    # Quantity logic
    t_qty = 1
    if cat not in ['Electronics']:
        t_qty = np.random.randint(1, 6)
        
    # Price logic
    price = price_lookup.get((sample_date, p_id), prod_info[1])
    total = round(t_qty * price, 3)
    
    transaction_rows.append([f'T{str(i).zfill(4)}', u_id, p_id, t_qty, total, sample_date])

df_trans = pd.DataFrame(transaction_rows, columns=['transaction_id', 'user_id', 'product_id', 'quantity', 'total_amount', 'date'])
df_trans.to_csv('backend/data/transactions.csv', index=False)

print("Successfully generated sales_data.csv and transactions.csv in backend/data/")