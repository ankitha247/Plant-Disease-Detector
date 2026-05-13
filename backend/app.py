from dotenv import load_dotenv
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import json
import io
from groq import Groq
load_dotenv()
app = Flask(__name__)
CORS(app)

# Groq AI Client - replace with your actual API key
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def get_ai_precautions(disease_name):
    clean_name = disease_name.replace("___", " ").replace("_", " ")
    
    try:
        chat_completion = groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert agricultural plant pathologist with 20 years of experience. You give practical, specific advice to farmers about plant diseases."
                },
                {
                    "role": "user",
                    "content": f"""A plant disease has been detected: {clean_name}

Please provide:
1. A brief description of this disease in 2-3 sentences
2. Exactly 5 specific practical precautions a farmer should take immediately
3. Severity level - choose only one: None, Medium, High, or Critical

Respond ONLY in this exact JSON format with no extra text:
{{
    "description": "your description here",
    "precautions": [
        "precaution 1",
        "precaution 2",
        "precaution 3",
        "precaution 4",
        "precaution 5"
    ],
    "severity": "Medium"
}}"""
                }
            ],
            model="llama-3.3-70b-versatile",
            temperature=0.3,
            max_tokens=1024
        )
        
        response_text = chat_completion.choices[0].message.content
        response_text = response_text.strip()
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
        
        result = json.loads(response_text)
        return result
        
    except Exception as e:
        print(f"Groq API error: {e}")
        return {
            "description": f"{clean_name} has been detected in your plant. Please take immediate action.",
            "precautions": [
                "Remove and destroy infected plant parts immediately",
                "Apply appropriate fungicide or pesticide",
                "Improve air circulation around plants",
                "Avoid overhead watering",
                "Consult a local agricultural expert"
            ],
            "severity": "Medium"
        }

# Load model and class names
print("Loading model...")
model = tf.keras.models.load_model('model/plant_model.h5')

with open('class_names.json', 'r') as f:
    class_names = json.load(f)

print("Model loaded!")

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    img = Image.open(io.BytesIO(file.read())).convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = np.argmax(predictions[0])
    confidence = float(predictions[0][predicted_class] * 100)
    disease_name = class_names[predicted_class]

    # AI generates precautions dynamically
    disease_info = get_ai_precautions(disease_name)

    top5_idx = np.argsort(predictions[0])[-5:][::-1]
    top5 = [
        {
            'disease': class_names[i],
            'confidence': float(predictions[0][i] * 100)
        }
        for i in top5_idx
    ]

    return jsonify({
        'disease': disease_name,
        'confidence': round(confidence, 2),
        'description': disease_info['description'],
        'precautions': disease_info['precautions'],
        'severity': disease_info['severity'],
        'top5': top5
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'running'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)