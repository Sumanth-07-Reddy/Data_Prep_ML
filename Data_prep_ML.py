import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Load the dataset
url = "https://raw.githubusercontent.com/dsrscientist/dataset1/master/used_cars.csv"
df = pd.read_csv(url)

print("Original Shape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())
print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates()


numeric_cols = df.select_dtypes(include=[np.number]).columns

for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        skewness = df[col].skew()
        if abs(skewness) > 0.5:          
            df[col] = df[col].fillna(df[col].median())
            print(f"Imputed {col} with Median (skewed)")
        else:
            df[col] = df[col].fillna(df[col].mean())
            print(f"Imputed {col} with Mean")

print("\nShape after cleaning:", df.shape)


categorical_cols = ['fuel_type', 'seller_type', 'transmission_type', 'owner_type'] 
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nColumns after One-Hot Encoding:\n", df.columns.tolist())

X = df.drop(columns=['selling_price'])
y = df['selling_price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n✅ Scaling applied successfully after train-test split (No Data Leakage)")
print("Final Scaled Train Shape:", X_train_scaled.shape)