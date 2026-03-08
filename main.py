from flask import Flask, render_template, jsonify, request
from flask_cors import CORS
import sounddevice as sd
import numpy as np
from groq import Groq
import os
import time
import os
import time
import json
import threading
from dotenv import load_dotenv

# --- Configuration & State ---
CONFIG_FILE = "config.json"

class ConfigManager:
    @staticmethod
    def load():
        default_config = {
            "dictionary": [],
            "tone": "Casual",
            "context": "",
            "forbiddenWords": []
        }
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    return {**default_config, **json.load(f)}
            except:
                pass
        return default_config

    @staticmethod
    def save(config):
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)

# --- Services ---
# Load Environment Variables
if os.path.exists('.env.local'):
    load_dotenv('.env.local')
else:
    load_dotenv()

API_KEY = os.getenv("GROQ_API_KEY")

class GroqService:
    def __init__(self, api_key):
        if not api_key:
            self.client = None
        else:
            try:
                self.client = Groq(api_key=api_key)
            except Exception as e:
                print(f"Groq Config Error: {e}")
                self.client = None

    def translate(self, file_path, config):
        if not self.client:
            return {"balti": "Error", "english": "API Key Missing"}

        try:
            # 1. Transcribe audio with Groq Whisper
            with open(file_path, "rb") as file:
                transcription = self.client.audio.transcriptions.create(
                  file=(file_path, file.read()),
                  model="whisper-large-v3"
                )
            
            transcribed_text = transcription.text
            
            # Format Dictionary and Config
            dict_str = "\n".join([f"- {d['balti']} -> {d['english']}" for d in config.get('dictionary', [])])
            forbidden_str = ", ".join(config.get('forbiddenWords', []))

            prompt = f"""
            You are an expert Balti-to-English translator.
            
            CONFIGURATION:
            - Context: {config.get('context', 'General')}
            - Tone: {config.get('tone', 'Casual')}
            - Blocked Words: {forbidden_str}
            
            CUSTOM DICTIONARY:
            {dict_str}
            
            TASK & GUIDELINES:
            1. You will receive a phonetic transcription of Balti speech. Transcribe it correctly in Balti based on phonetic sounds and context.
            2. Translate the transcribed Balti to English.
            3. IMPORTANT: Use the CUSTOM DICTIONARY as your source of truth. If a word sounds like an entry in the dictionary, use that exact entry.
            4. STRICT: Do NOT hallucinate longer phrases if it's clearly a short phrase or single word.
            
            RESPONSE FORMAT (JSON ONLY):
            {{ "balti": "...", "english": "..." }}
            """

            response = self.client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": transcribed_text}
                ],
                response_format={"type": "json_object"}
            )
            
            try:
                os.remove(file_path)
            except: 
                pass

            text = response.choices[0].message.content.strip()
            return json.loads(text)

        except Exception as e:
            print(f"Translation Error: {e}")
            return {"balti": "Error", "english": "Translation Failed"}

# --- Flask App ---
app = Flask(__name__)
CORS(app)

# Initialize Services
groq_service = GroqService(API_KEY)
config = ConfigManager.load()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/api/config', methods=['GET', 'POST'])
def handle_config():
    global config
    if request.method == 'POST':
        config = request.json
        ConfigManager.save(config)
        return jsonify({"status": "saved"})
    return jsonify(config)

@app.route('/api/record', methods=['POST'])
def handle_record():
    if 'audio' not in request.files:
        return jsonify({"balti": "Error", "english": "No audio file provided"})
        
    audio_file = request.files['audio']
    if audio_file.filename == '':
        return jsonify({"balti": "Error", "english": "No audio file selected"})

    # Save incoming webm/wav to a temporary location
    temp_path = "temp_recording" + os.path.splitext(audio_file.filename)[1]
    audio_file.save(temp_path)
    
    result = groq_service.translate(temp_path, config)
    return jsonify(result)

if __name__ == "__main__":
    print("Starting Balti Voice AI Web Server...")
    # Use PORT from env if available (Render), else 5000 (Local)
    port = int(os.environ.get("PORT", 5000))
    # Note: webbrowser open removed for server environments
    app.run(host='0.0.0.0', port=port, debug=False)
