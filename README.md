# Industrial Edge AI – PyTorch Autoencoder Anomaly Detection (S7-1500)
#industrial-edge-ai-autoencoder: Syväoppimispohjainen PyTorch Autoencoder (3 -> 8 -> 2 -> 8 -> 3), joka tunnistaa monimuuttujapoikkeamat rekonstruktiovirheen (MSE) perusteella valmiiksi opetetulla mallilla (model.pth, scaler.pkl).

Yhteinen OT/IT-infrastruktuuri: Molemmat (industrial-edge-ai sekä industrial-edge-ai-autoencoder) hyödyntävät samaa OPC UA -yhteyttä, FlowFuse Dashboard 2.0 -käyttöliittymää ja suljetun silmukan automaattipalautusta S7-1500-logiikalle.

Deep learning -based real-time anomaly detection and closed-loop fault recovery for a **Siemens S7-1500 PLC**, using **OPC UA**, **Node-RED (Dashboard 2.0)**, **MQTT**, and a **PyTorch Autoencoder**.

## Architecture
1. **Siemens S7-1500 PLC:** Simulates motor telemetry (	temperature, vibration, current) and exposes tags via an OPC UA server.
2. **Node-RED & FlowFuse Dashboard 2.0:** Reads OPC UA values, publishes sensor JSON payloads to MQTT (factory/motor1/sensors), visualizes live gauges/charts, and executes closed-loop recovery (SimulateFault = FALSE) when 3 consecutive anomalies are detected.
3. **PyTorch Autoencoder (edge_ai_detector.py):** Scales incoming telemetry with StandardScaler (scaler.pkl) and passes it through a 3 -> 8 -> 2 -> 8 -> 3 neural network (model.pth). Anomalies are detected when the reconstruction error (MSE) exceeds the threshold (4.0).

## Quick Start
1. **Install dependencies:**
   ```bash
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
Train the Autoencoder (optional, pre-trained model.pth & scaler.pkl included):

Bash
python train_model.py
Start the Edge AI detector:

Bash
python edge_ai_detector.py
Open Operator Dashboard: Navigate to http://localhost:1880/dashboard and click Simuloi vika to test real-time anomaly detection and automatic PLC recovery.
### 2. Testaa vikasimulointi
Käynnistä sen jälkeen `python edge_ai_detector.py` uudelleen ja paina Node-RED Dashboardilta **Simuloi vika** — näet terminaalissa ja kojelaudan Z-score/MSE-mittarissa, kuinka MSE-virhe pomppaa yli `10.0`:n ja palautuu automaattisesti 3 sekunnin kuluttua normaaliksi!
