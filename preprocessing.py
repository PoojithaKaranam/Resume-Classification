import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

# ✅ Step 1: Load the resume dataset
data = pd.read_csv('resumes.csv')

# ✅ Step 2: Convert 'Education' text to numbers using Label Encoding
label_encoder = LabelEncoder()
data['Education'] = label_encoder.fit_transform(data['Education'])

# ✅ Step 3: Split the dataset into features (X) and target (y)
X = data.drop('Shortlisted', axis=1)
y = data['Shortlisted']

# ✅ Step 4: Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ✅ Step 5: Print summary to confirm everything works
print("✅ Preprocessing completed successfully!")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("\nFirst few rows of training data:")
print(X_train.head())
