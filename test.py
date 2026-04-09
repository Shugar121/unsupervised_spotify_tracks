import joblib
import numpy as np

model = joblib.load("kmeans_model.pkl")


sample = np.array([[0.7, 0.8, -5, 0.05, 0.1, 0.0, 0.2, 0.9, 120]])

result = model.predict(sample)

print("Cluster:", result[0])