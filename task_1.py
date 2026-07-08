import pandas as pd
import numpy as np
from datetime import datetime

def analyze_and_predict_gas_prices(file_path, input_date_str):
    df = pd.read_csv(file_path)
    df['Dates'] = pd.to_datetime(df['Dates'])
    df = df.sort_values('Dates').reset_index(drop=True)
    
    start_date = df['Dates'].min()
    end_date = df['Dates'].max()
    df['Days'] = (df['Dates'] - start_date).dt.days
    
    A, B = np.polyfit(df['Days'], df['Prices'], 1)
    df['Trend'] = A * df['Days'] + B
    df['Detrended'] = df['Prices'] - df['Trend']
    df['Month'] = df['Dates'].dt.month
    monthly_seasonality = df.groupby('Month')['Detrended'].mean().to_dict()
    
    input_date = pd.to_datetime(input_date_str)
    days_since_start = (input_date - start_date).days
    
    if start_date <= input_date <= end_date:
        estimated_price = np.interp(days_since_start, df['Days'], df['Prices'])
        method_used = "Interpolated (Historical)"
    else:
        trend_val = (A * days_since_start) + B
        seasonality_val = monthly_seasonality.get(input_date.month, 0)
        estimated_price = trend_val + seasonality_val
        method_used = "Extrapolated (Future/Past)"
        
    return estimated_price, method_used

if __name__ == "__main__":
    csv_file = 'Nat_Gas.csv' 
    
    print("--- Natural Gas Price Estimator ---")
    print("Type 'quit' or 'exit' at any time to stop.\n")
    
    while True:
        user_input = input("Enter a date (YYYY-MM-DD): ").strip()
        
        if user_input.lower() in ['quit', 'exit']:
            print("Exiting estimator. Goodbye!")
            break
            
        price, method = analyze_and_predict_gas_prices(csv_file, user_input)
        print(f"> Estimated Price: ${price:.2f} | Method: {method}\n")
