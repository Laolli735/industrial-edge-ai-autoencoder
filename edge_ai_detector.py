import json
import time
import joblib
import numpy as np
import torch
import torch.nn as nn
import paho.mqtt.client as mqtt

MQTT_BROKER = "127.0.0.1"
MQTT_PORT = 1883
TOPIC_SENSORS = "factory/motor1/sensors"
TOPIC_ALERTS = "factory/motor1/alerts"

# Kynnysarvo MSE-rekonstruktiovirheelle (normaalitila ~0.01-0.05, vikatila > 10.0)
MSE_THRESHOLD = 4.0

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

# Ladataan opetettu skaalain ja PyTorch-malli
scaler = joblib.load("scaler.pkl")
model = MotorAutoencoder()
model.load_state_dict(torch.load("model.pth", weights_only=True))
model.eval()

def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"Yhdistetty MQTT-brokeriin ({MQTT_BROKER}:{MQTT_PORT}) – Autoencoder valmiina")
    client.subscribe(TOPIC_SENSORS)

def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode("utf-8"))
        temp = float(data["temperature"])
        vib = float(data["vibration"])
        curr = float(data["current"])

        # Skaalataan syöte ja lasketaan rekonstruktiovirhe (MSE)
        x_raw = np.array([[temp, vib, curr]])
        x_scaled = scaler.transform(x_raw)
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

        with torch.no_grad():
            reconstructed = model(x_tensor)
            mse_error = torch.mean((x_tensor - reconstructed) ** 2).item()

        anomaly = mse_error > MSE_THRESHOLD
        status_str = "HÄLYTYS (VIKA)" if anomaly else "NORMAALI"
        print(f"[{status_str}] T={temp}°C | Vib={vib} mm/s | I={curr} A | MSE-virhe={mse_error:.2f}")

        alert_payload = {
            "motor_id": "motor1",
            "anomaly_detected": anomaly,
            "z_score": round(mse_error, 2),  # Yhteensopiva Node-RED Dashboardin kanssa
            "sensors": {
                "temperature": temp,
                "vibration": vib,
                "current": curr
            },
            "plc_fault_flag": data.get("fault_simulated", False),
            "timestamp": data.get("timestamp", "")
        }
        client.publish(TOPIC_ALERTS, json.dumps(alert_payload))

    except Exception as e:
        print(f"Virhe viestin käsittelyssä: {e}")

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.on_connect = on_connect
client.on_message = on_message
client.connect(MQTT_BROKER, MQTT_PORT, 60)
client.loop_forever()