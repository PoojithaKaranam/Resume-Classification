import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Load the CSV data
data = pd.read_csv('resumes.csv')

# Encode the 'Education' column
le = LabelEncoder()
data['Education'] = le.fit_transform(data['Education'])

# Split features and target
X = data.drop('Shortlisted', axis=1)
y = data['Shortlisted']

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create a simple ANN model
model = Sequential()
model.add(Dense(16, input_dim=X.shape[1], activation='relu'))  # input layer
model.add(Dense(8, activation='relu'))                         # hidden layer
model.add(Dense(1, activation='sigmoid'))                      # output layer

# Compile the model
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Train the model
print("Training the model... 🚀")
model.fit(X_train, y_train, epochs=50, batch_size=4, verbose=1, validation_split=0.1)

# Evaluate on test data
loss, accuracy = model.evaluate(X_test, y_test)
print(f"\n✅ Model accuracy on test data: {accuracy:.2f}")
