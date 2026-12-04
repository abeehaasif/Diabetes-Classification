#Preprocesing Script


import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from imblearn.over_sampling import SMOTE

# read the dataset
data = pd.read_csv("synthetic_diabetes.csv")

# separate input features and target
X = data.drop("diabetes", axis=1)
y = data["diabetes"]

# split data into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# apply Min-Max Scaling
scaler = MinMaxScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# apply SMOTE to training data only
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)

# save processed data
pd.DataFrame(X_train).to_csv("data/processed/X_train.csv", index=False)
pd.DataFrame(X_test).to_csv("data/processed/X_test.csv", index=False)

y_train.to_csv("data/processed/y_train.csv", index=False)
y_test.to_csv("data/processed/y_test.csv", index=False)

# display results
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("\nTraining classes after SMOTE:")
print(y_train.value_counts())

print("\nTesting classes:")
print(y_test.value_counts())

print("\nPreprocessing completed!")
