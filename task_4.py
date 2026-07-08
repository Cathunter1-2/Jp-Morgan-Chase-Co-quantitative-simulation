import pandas as pd
import numpy as np

def calculate_log_likelihood(n, k):
    """
    Calculates the log-likelihood of a bucket.
    n: total records in the bucket
    k: number of defaults in the bucket
    """
    if n == 0:
        return 0.0
    p = k / n
    # If probability is 0 or 1, log(p) or log(1-p) is undefined, but the limit is 0
    if p == 0 or p == 1:
        return 0.0
    return k * np.log(p) + (n - k) * np.log(1 - p)

def quantize_fico_scores(df, num_buckets=10):
    """
    Uses Dynamic Programming to find the optimal FICO score bucket boundaries
    by maximizing the binomial log-likelihood.
    """
    # 1. Aggregate data by unique FICO scores for performance
    agg_df = df.groupby('fico_score')['default'].agg(['count', 'sum']).reset_index()
    agg_df.rename(columns={'count': 'n', 'sum': 'k'}, inplace=True)
    agg_df = agg_df.sort_values('fico_score').reset_index(drop=True)

    fico_scores = agg_df['fico_score'].values
    n_arr = agg_df['n'].values
    k_arr = agg_df['k'].values
    N_unique_scores = len(fico_scores)

    # 2. Precompute cumulative sums to quickly query any interval
    cum_n = np.zeros(N_unique_scores + 1, dtype=int)
    cum_k = np.zeros(N_unique_scores + 1, dtype=int)
    for i in range(N_unique_scores):
        cum_n[i+1] = cum_n[i] + n_arr[i]
        cum_k[i+1] = cum_k[i] + k_arr[i]

    # 3. Precompute log-likelihoods for all possible intervals [j, i-1]
    LL = np.zeros((N_unique_scores, N_unique_scores))
    for j in range(N_unique_scores):
        for i in range(j+1, N_unique_scores + 1):
            n_interval = cum_n[i] - cum_n[j]
            k_interval = cum_k[i] - cum_k[j]
            LL[j][i-1] = calculate_log_likelihood(n_interval, k_interval)

    # 4. Initialize DP Tables
    # dp[i][b] = Max log-likelihood for the first 'i' scores using 'b' buckets
    dp = np.full((N_unique_scores + 1, num_buckets + 1), -np.inf)
    dp[0][0] = 0.0
    
    # split tracks the index where the split happened to backtrack later
    split = np.zeros((N_unique_scores + 1, num_buckets + 1), dtype=int)

    # 5. Populate DP Table
    for b in range(1, num_buckets + 1):
        for i in range(1, N_unique_scores + 1):
            # Try placing the last boundary at every possible position 'j'
            for j in range(b - 1, i):
                current_val = dp[j][b-1] + LL[j][i-1]
                if current_val > dp[i][b]:
                    dp[i][b] = current_val
                    split[i][b] = j

    # 6. Backtrack to find the optimal boundaries
    boundaries = []
    curr_idx = N_unique_scores
    for b in range(num_buckets, 0, -1):
        prev_idx = split[curr_idx][b]
        boundaries.append(fico_scores[prev_idx])
        curr_idx = prev_idx

    boundaries.reverse()
    return boundaries

def create_rating_map(boundaries):
    """
    Creates a standardized mapping dictionary. 
    Lower rating (1) = Best Credit (Highest FICO)
    Higher rating (N) = Worst Credit (Lowest FICO)
    """
    rating_map = {}
    num_buckets = len(boundaries)
    
    # Reverse boundaries to start assigning Rating 1 to the highest FICO bracket
    boundaries_desc = sorted(boundaries, reverse=True)
    
    for i in range(num_buckets):
        rating = i + 1
        lower_bound = boundaries_desc[i]
        
        # The upper bound is the previous lower bound (or 850 max for the highest bucket)
        if i == 0:
            upper_bound = 850  
        else:
            upper_bound = boundaries_desc[i-1] - 1
            
        rating_map[f"Rating {rating}"] = f"FICO {lower_bound} to {upper_bound}"
        
    return rating_map
# 1. Load Data
df = pd.read_csv('Task 3 and 4_Loan_Data.csv')

# 2. Get Optimal Boundaries
optimal_boundaries = quantize_fico_scores(df, num_buckets=10)

# 3. Generate Rating Map
mapping = create_rating_map(optimal_boundaries)
for rating, fico_range in mapping.items():
    print(f"{rating}: {fico_range}")
