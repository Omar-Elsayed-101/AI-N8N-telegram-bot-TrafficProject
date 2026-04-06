# AI N8N Telegram Bot — Traffic Density Classifier

A traffic density classification system using a pre-trained TensorFlow/Keras model, exposed via a Flask API and integrated with an n8n automation workflow connected to Telegram.

## Project Structure

```
TrafficProject/
├── traffic_api.py        # Flask API serving the model
├── train_model.py        # Model training script
├── test_manual.py        # Manual testing script
├── traffic_model.h5      # Pre-trained Keras model
├── traffic_bot_v2.json   # n8n workflow export
├── dataset/              # Training/validation/testing images
└── requirements.txt      # Python dependencies
```

## Setup

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Flask API

```bash
python traffic_api.py
```

The API will start on `http://localhost:5000`.

### 3. Expose API with ngrok

```bash
ngrok http 5000
```

Copy the generated HTTPS URL — you'll need it for the n8n webhook.

### 4. Import the n8n Workflow

1. Start n8n (see below)
2. Open `http://localhost:5678`
3. Go to **Workflows → Import from file**
4. Select `traffic_bot_v2.json`
5. Update the HTTP Request node URL to point to your Flask API

### 5. Start n8n with Docker

```bash
docker run -d \
  --name n8n_saved \
  -p 5678:5678 \
  -e N8N_DIAGNOSTICS_ENABLED=false \
  -e WEBHOOK_URL="https://<your-ngrok-url>" \
  -v "$(pwd)/n8n_data:/home/node/.n8n" \
  n8nio/n8n
```

Open n8n at `http://localhost:5678`.

## How It Works

1. User sends a traffic image to the Telegram bot
2. n8n receives the image via webhook and forwards it to the Flask API
3. The Flask API runs inference using the pre-trained model (`traffic_model.h5`)
4. The classification result (e.g., low/medium/high density) is sent back to the user via Telegram
