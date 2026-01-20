import pandas as pd
import numpy as np
from keras.models import Sequential
from keras.layers import Dense
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Load data
data = pd.read_csv("resumes.csv")

# Label encode Education
edu_encoder = LabelEncoder()
data["Education"] = edu_encoder.fit_transform(data["Education"])

# Convert Domain to binary
data["Domain"] = data["Domain"].map({"Yes": 1, "No": 0})

# Prepare inputs and outputs
X = data.drop("Shortlisted", axis=1)
y = data["Shortlisted"]

# Split and build ANN model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = Sequential()
model.add(Dense(16, input_shape=(X.shape[1],), activation="relu"))
model.add(Dense(8, activation="relu"))
model.add(Dense(1, activation="sigmoid"))

model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=50, batch_size=4, validation_split=0.1)

# Save model
model.save("resume_model.keras", save_format="keras")
