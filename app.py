from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import requests
import os

app = Flask(__name__)
CORS(app)

HUGGING_FACE_TOKEN = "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"
API_URL = "https://api-inference.huggingface.co/models/MIT/ast-finetuned-audioset-10-10-0.4593"

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "EchoPulse Backend Running", "version": "1.0"})

@app.route('/classify', methods=['POST'])
def classify_audio():
    try:
        if 'audio' not in request.files:
            return jsonify({"error": "No audio file provided"}), 400
        
        audio_file = request.files['audio']
        audio_bytes = audio_file.read()
        audio_base64 = base64.b64encode(audio_bytes).decode('utf-8')
        
        print(f"Received audio: {len(audio_bytes)} bytes")
        
        response = requests.post(
            API_URL,
            headers={
                "Authorization": f"Bearer {HUGGING_FACE_TOKEN}",
                "Content-Type": "application/json"
            },
            json={"inputs": audio_base64},
            timeout=30
        )
        
        if response.status_code != 200:
            return jsonify({"error": f"AI API error: {response.status_code}"}), 500
        
        result = response.json()
        print(f"AI Result: {result}")
        
        if result and len(result) > 0:
            top_prediction = result[0]
            label = top_prediction.get('label', '').lower()
            score = top_prediction.get('score', 0)
            
            sound_type = None
            if 'car horn' in label or 'honking' in label:
                sound_type = 'car_horn'
            elif 'siren' in label:
                sound_type = 'siren'
            elif 'doorbell' in label or 'door bell' in label:
                sound_type = 'doorbell'
            elif 'glass' in label and 'break' in label:
                sound_type = 'glass_breaking'
            elif 'alarm' in label:
                sound_type = 'alarm'
            elif 'baby' in label or 'infant' in label:
                sound_type = 'baby_crying'
            
            return jsonify({
                "sound_type": sound_type,
                "label": top_prediction.get('label'),
                "confidence": score,
                "raw_result": result
            })
        
        return jsonify({"sound_type": None, "message": "No sound detected"})
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)