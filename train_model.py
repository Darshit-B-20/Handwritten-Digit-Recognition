import os
import gzip
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score

# Direct reliable MNIST mirror (bypasses TensorFlow DLL & sklearn ARFF bugs)
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}

os.makedirs("mnist_raw", exist_ok=True)
for name, filename in FILES.items():
    path = os.path.join("mnist_raw", filename)
    if not os.path.exists(path):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(BASE_URL + filename, path)

def load_images(path):
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), np.uint8, offset=16)
    return data.reshape(-1, 784)

def load_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)

print("1. Loading 70,000 real MNIST (28x28) images...")
X_train = load_images("mnist_raw/train-images-idx3-ubyte.gz")
y_train = load_labels("mnist_raw/train-labels-idx1-ubyte.gz")
X_test = load_images("mnist_raw/t10k-images-idx3-ubyte.gz")
y_test = load_labels("mnist_raw/t10k-labels-idx1-ubyte.gz")
# Save 2,000 sample rows as CSV (Mandatory Dataset file for GitHub)
print("2. Saving mnist_dataset.csv...")
df = pd.DataFrame(X_test[:2000])
df.insert(0, "label", y_test[:2000])
df.to_csv("mnist_dataset.csv", index=False)

# Normalize (0-255 -> 0-1)
X_train = X_train.astype(np.float32) / 255.0
X_test = X_test.astype(np.float32) / 255.0

print("3. Training Neural Network on 28x28 MNIST (takes ~1-2 min)...")
model = MLPClassifier(
    hidden_layer_sizes=(256, 128),
    activation="relu",
    solver="adam",
    max_iter=20,
    random_state=42,
    verbose=True
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, y_pred)
print(f"\nFinal Test Accuracy: {test_acc * 100:.2f}%")

joblib.dump(model, "digit_model.pkl")
print("4. Saved digit_model.pkl!")

plt.figure(figsize=(8, 4))
plt.plot(model.loss_curve_, color="#00d4ff", linewidth=2)
plt.title("Neural Network Training Loss Curve (MNIST 28x28)")
plt.xlabel("Iteration (Epoch)")
plt.ylabel("Loss")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("training_history.png")
print("5. Saved training_history.png!")