#https://drive.google.com/file/d/1uzbhec5TW_OjFr4UUZkoMm0rpyvYdhZw/view
import pandas as pd
import numpy as np
from collections import Counter

# Load the dataset
file_path = r'C:\Users\abhin\Desktop\3rd yr\skill lab\practice,\mail_data.csv'
data = pd.read_csv(file_path)

# Encode the labels manually (spam: 1, ham: 0)
data['Category'] = data['Category'].apply(lambda x: 1 if x == 'spam' else 0)

# Feature: Use message length as a basic feature
data['Message_Length'] = data['Message'].apply(len)


# Split the dataset into training and testing sets manually
def train_test_split(X, y, test_size=0.2, random_seed=42):
    np.random.seed(random_seed)
    indices = np.arange(len(X))
    np.random.shuffle(indices)

    split_idx = int(len(X) * (1 - test_size))
    train_indices = indices[:split_idx]
    test_indices = indices[split_idx:]

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]


X = data['Message_Length'].values.reshape(-1, 1)  # Feature: Message length
y = data['Category'].values  # Labels: 1 (spam), 0 (ham)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)


# Custom KNN class
class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    def predict(self, X):
        return [self._predict(x) for x in X]

    def _predict(self, x):
        # Compute distances to all training points
        distances = [np.abs(x - x_train) for x_train in self.X_train]
        # Get indices of k nearest neighbors
        k_indices = np.argsort(distances, axis=0)[:self.k]
        # Get the labels of the k nearest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices.ravel()]
        # Perform majority voting
        most_common = Counter(k_nearest_labels).most_common(1)
        return most_common[0][0]


# Instantiate the KNN classifier and make predictions
knn = KNN(k=3)
knn.fit(X_train, y_train)

# Predict on the test set
y_pred = knn.predict(X_test)

# Evaluate the classifier's accuracy
accuracy = np.sum(y_pred == y_test) / len(y_test)
print(f"Accuracy: {accuracy:.2%}")