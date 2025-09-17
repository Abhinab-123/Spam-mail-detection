import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

# Load the dataset
file_path = r'C:\Users\abhin\Desktop\3rd yr\skill lab\practice\mail_data.csv'
data = pd.read_csv(file_path)

# Encode labels (spam: 1, ham: 0)
data['Category'] = data['Category'].apply(lambda x: 1 if x == 'spam' else 0)

# Feature: Use message length as a basic feature
data['Message_Length'] = data['Message'].apply(len)

# Split the dataset into training and testing sets
X = data[['Message_Length']].values  # Features: message length
y = data['Category'].values          # Labels: spam (1) or ham (0)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize the features to improve model performance
X_train = (X_train - np.mean(X_train)) / np.std(X_train)
X_test = (X_test - np.mean(X_train)) / np.std(X_train)

# Instantiate the SVM model
svm_model = SVC(kernel='linear')  # Using linear kernel for simplicity

# Train the model
svm_model.fit(X_train, y_train)

# Predict on the test set
y_pred = svm_model.predict(X_test)

# Evaluate the model's accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2%}")