import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import load_model

# Load the CSV to get encoding info
data = pd.read_csv('resumes.csv')
le = LabelEncoder()
data['Education'] = le.fit_transform(data['Education'])

# Load the trained model
from tensorflow.keras.models import Sequential
model = Sequential()
model.add(Dense(16, input_dim=6, activation='relu'))
model.add(Dense(8, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Load weights (from training)
# Instead of using saved model, we retrain quickly here for demo
X = data.drop('Shortlisted', axis=1)
y = data['Shortlisted']
model.fit(X, y, epochs=50, batch_size=4, verbose=0)

# 👉 Sample input to test (change values to simulate new data)
# Format: [Experience, Encoded Education, SkillsMatched, Certifications, Projects, DomainMatch]
new_resume = np.array([[3, le.transform(['M.Tech'])[0], 4, 1, 3, 1]])

# Predict
prediction = model.predict(new_resume)[0][0]

print(f"\n📄 Prediction score: {prediction:.2f}")
if prediction >= 0.5:
    print("✅ Resume should be shortlisted.")
else:
    print("❌ Resume should NOT be shortlisted.")
