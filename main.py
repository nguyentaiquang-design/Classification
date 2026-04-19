import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ==========================================
# 1. CREATE MOCK DATA
# ==========================================
# In real projects, you would load a dataset like:
# df = pd.read_csv('credit_data.csv')
np.random.seed(42)
data_size = 1000

data = {
    'Age': np.random.randint(18, 70, size=data_size),
    'Annual_Income': np.random.randint(20000, 150000, size=data_size),
    'Num_Bank_Accounts': np.random.randint(1, 10, size=data_size),
    'Num_Credit_Cards': np.random.randint(1, 8, size=data_size),
    'Interest_Rate': np.random.randint(5, 30, size=data_size),
    'Num_of_Loans': np.random.randint(0, 10, size=data_size),
    'Delay_from_due_date': np.random.randint(0, 60, size=data_size),
    'Outstanding_Debt': np.random.uniform(0, 5000, size=data_size),
    'Credit_History_Age': np.random.randint(1, 30, size=data_size),  # in years
    'Payment_Behaviour': np.random.choice(['Low_spent', 'High_spent', 'Average_spent'], size=data_size),

    # Target column
    'Credit_Score': np.random.choice(['Good', 'Standard', 'Poor'], size=data_size, p=[0.3, 0.5, 0.2])
}

df = pd.DataFrame(data)

print("Sample data:")
print(df.head())
print("-" * 50)

# ==========================================
# 2. DATA PREPROCESSING
# ==========================================
# 2.1 Encode categorical data
le_behavior = LabelEncoder()
df['Payment_Behaviour'] = le_behavior.fit_transform(df['Payment_Behaviour'])

# 2.2 Split features and target
X = df.drop('Credit_Score', axis=1)
y = df['Credit_Score']

# 2.3 Train-test split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2.4 Scale the features
# Helps the model learn better, especially with large-value features like Annual_Income
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 3. MODEL TRAINING
# ==========================================
# Using Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# ==========================================
# 4. MODEL EVALUATION
# ==========================================
y_pred = model.predict(X_test_scaled)

print("\nACCURACY:")
print(round(accuracy_score(y_test, y_pred), 4))

print("\nCLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred))

# ==========================================
# 5. PREDICTING FOR A NEW CUSTOMER
# ==========================================
# Example customer with values matching the feature columns
new_customer = np.array([[30, 60000, 2, 2, 10, 1, 5, 500, 5, 1]])  # 1 = encoded Payment_Behaviour
new_customer_scaled = scaler.transform(new_customer)
prediction = model.predict(new_customer_scaled)

print(f"\nPredicted credit score for the new customer: {prediction[0]}")