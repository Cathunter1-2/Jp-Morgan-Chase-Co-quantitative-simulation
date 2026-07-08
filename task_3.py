import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


df = pd.read_csv('Task 3 and 4_Loan_Data.csv')


X = df.drop(columns=['customer_id', 'default'])
y = df['default']


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


model = LogisticRegression(random_state=42)
model.fit(X_scaled, y)


def calculate_expected_loss(borrower_details, trained_model, fitted_scaler):
    """
    Calculates the Expected Loss of a loan.
    
    :param borrower_details: A dictionary containing the borrower's metrics.
    :param trained_model: The trained Logistic Regression model.
    :param fitted_scaler: The scaler fitted on the training data.
    :return: A dictionary containing the PD and Expected Loss.
    """
   
    borrower_df = pd.DataFrame([borrower_details])
   
    borrower_scaled = fitted_scaler.transform(borrower_df)
    
   
    pd_estimate = trained_model.predict_proba(borrower_scaled)[0][1]
    
   
    recovery_rate = 0.10
    lgd = 1.0 - recovery_rate
    
    
    ead = borrower_details['loan_amt_outstanding']
    
   
    expected_loss = pd_estimate * ead * lgd
    
    return {
        "probability_of_default": pd_estimate,
        "expected_loss_usd": expected_loss
    }


sample_applicant = {
    'credit_lines_outstanding': 5,
    'loan_amt_outstanding': 1958.93,
    'total_debt_outstanding': 8228.75,
    'income': 26648.44,
    'years_employed': 2,
    'fico_score': 572
}

result = calculate_expected_loss(sample_applicant, model, scaler)

print("\n--- Loan Assessment ---")
print(f"Probability of Default: {result['probability_of_default'] * 100:.2f}%")
print(f"Expected Loss: ${result['expected_loss_usd']:,.2f}")
