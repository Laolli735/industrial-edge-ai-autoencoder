import torch
import torch.nn as nn
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

# 1. Simuloidaan 5000 mittauspistettä TERVEESTÄ moottorista
np.random.seed(42)
n_samples = 5000
temp = np.random.normal(60.0, 1.5, n_samples)       # Lämpötila (°C)
vibration = np.random.normal(1.2, 0.15, n_samples) # Tärinä (mm/s)
current = np.random.normal(15.0, 0.5, n_samples)   # Virta (A)

X_train = np.column_stack((temp, vibration, current))

# Skaalataan data välille ~0-1 (kriittistä neuroverkoille)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_train)
joblib.dump(scaler, "scaler.pkl")

# 2. Määritellään Autoencoder-neuroverkko
class MotorAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(3, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 3)
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))

model = MotorAutoencoder()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 3. Opetetaan malli
inputs = torch.tensor(X_scaled, dtype=torch.float32)
for epoch in range(150):
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, inputs)
    loss.backward()
    optimizer.step()

torch.save(model.state_dict(), "model.pth")
print(f"Malli opetettu ja tallennettu! Lopullinen virhe (MSE): {loss.item():.5f}")
