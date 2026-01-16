import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Dummy training data
X = np.array([
    [1, 1, 500],
    [2, 1, 800],
    [2, 2, 1000],
    [3, 2, 1500],
    [3, 3, 1800],
    [4, 3, 2200],
    [4, 4, 2500]
])
y = np.array([50000, 80000, 100000, 150000, 180000, 220000, 250000])

# Build model
model = Sequential()
model.add(Dense(8, input_dim=3, activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

# Train
model.fit(X, y, epochs=300, verbose=0)

# Save WITHOUT compile config
model.save("model.h5", include_optimizer=False)

print("Model trained and saved as model.h5")
