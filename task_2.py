import pandas as pd
from datetime import datetime

def price_storage_contract(
    injections, 
    withdrawals, 
    csv_path, 
    max_rate, 
    max_volume, 
    storage_cost_per_day
):
    """
    Prices a natural gas storage contract based on a CSV file of forward/historical prices.
    """

    df = pd.read_csv(csv_path)
    df['Dates'] = pd.to_datetime(df['Dates'])
    df = df.sort_values('Dates').set_index('Dates')
    
    start_date = df.index.min()
    end_date = df.index.max()
    daily_index = pd.date_range(start=start_date, end=end_date, freq='D')
    
    df_daily = df.reindex(daily_index)
    df_daily['Prices'] = df_daily['Prices'].interpolate(method='time')
    
    def get_price(date_obj):
        if date_obj in df_daily.index:
            return df_daily.loc[date_obj, 'Prices']
        else:
            raise ValueError(f"Date {date_obj.strftime('%Y-%m-%d')} is out of bounds for the CSV data.")

    events = []
    for date_str, vol in injections:
        events.append({'date': pd.to_datetime(date_str), 'type': 'inject', 'volume': vol})
    for date_str, vol in withdrawals:
        events.append({'date': pd.to_datetime(date_str), 'type': 'withdraw', 'volume': vol})
        
    events.sort(key=lambda x: x['date'])
    
    current_volume = 0.0
    total_cash_flow = 0.0
    last_date = None
    log = []

    for event in events:
        current_date = event['date']
        date_str = current_date.strftime('%m/%d/%y')
        
    
        if last_date is not None:
            days_passed = (current_date - last_date).days
            cost = days_passed * current_volume * storage_cost_per_day
            total_cash_flow -= cost
            log.append(f"Storage cost for {days_passed} days: -${cost:.2f} (Holding {current_volume} units)")
            
    
        transacted_volume = min(event['volume'], max_rate)
        if transacted_volume < event['volume']:
            log.append(f"WARNING: Volume capped at max rate of {max_rate} on {date_str}")
        
        
        price_on_date = get_price(current_date)
        
        if event['type'] == 'inject':
            available_space = max_volume - current_volume
            actual_injection = min(transacted_volume, available_space)
            
            cash_out = actual_injection * price_on_date
            total_cash_flow -= cash_out
            current_volume += actual_injection
            
            log.append(f"{date_str} - Injected {actual_injection} units @ ${price_on_date:.2f}: -${cash_out:.2f}")
            if actual_injection < transacted_volume:
                log.append(f"WARNING: Injection capped due to max capacity on {date_str}")
                
        elif event['type'] == 'withdraw':
            actual_withdrawal = min(transacted_volume, current_volume)
            
            cash_in = actual_withdrawal * price_on_date
            total_cash_flow += cash_in
            current_volume -= actual_withdrawal
            
            log.append(f"{date_str} - Withdrew {actual_withdrawal} units @ ${price_on_date:.2f}: +${cash_in:.2f}")
            if actual_withdrawal < transacted_volume:
                log.append(f"WARNING: Withdrawal capped due to insufficient inventory on {date_str}")
                
        last_date = current_date

    log.append(f"FINAL CONTRACT VALUE: ${total_cash_flow:.2f}")
    
    return {
        "value": total_cash_flow,
        "log": log
    }
test_injections = [
    ('06/15/21', 5000), 
    ('07/15/21', 5000)
]
test_withdrawals = [
    ('01/15/22', 5000), 
    ('02/15/22', 5000)
]


result = price_storage_contract(
    injections=test_injections,
    withdrawals=test_withdrawals,
    csv_path='Nat_Gas.csv',
    max_rate=6000,
    max_volume=15000,
    storage_cost_per_day=0.002
)

for entry in result['log']:
    print(entry)
