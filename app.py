# app.py (Flask)
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import torch
from transformers import AutoTokenizer
import os

# Impor modul-modul yang telah Anda buat
from models.summarizer_model import EnhancedExtractiveSum
from utils.preprocessing import init_tokenizer, tokenize_text_bert, enhanced_sentence_split
from utils.postprocessing import postprocess_summary_prediction

app = Flask(__name__)
CORS(app) # Mengaktifkan CORS

# --- Variabel Global ---
NLP_MODEL = None
TOKENIZER = None
MODEL_BASE_NAME = 'bert-base-multilingual-cased'
MODEL_PATH = os.path.join(os.path.dirname(__file__), "best_enhanced_extractive_sum.pt")

# --- Fungsi untuk memuat model dan tokenizer ---
def load_resources():
    global NLP_MODEL, TOKENIZER
    print(f"Attempting to load model from: {MODEL_PATH}")
    try:
        TOKENIZER = init_tokenizer(MODEL_BASE_NAME)

        NLP_MODEL = EnhancedExtractiveSum(
            model_name=MODEL_BASE_NAME,
            num_labels=2,
            model_type='bert'
        )

        NLP_MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        NLP_MODEL.eval()
        print("Model and tokenizer loaded successfully!")
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}. Please ensure it's in the same directory.")
        NLP_MODEL = None
        TOKENIZER = None
    except Exception as e:
        print(f"An unexpected error occurred while loading resources: {e}")
        NLP_MODEL = None
        TOKENIZER = None

# Muat sumber daya saat aplikasi Flask dimulai
with app.app_context():
    load_resources()

# --- Endpoint untuk melayani halaman HTML (Opsional) ---
@app.route('/')
def index():
    # Asumsi Anda memiliki folder 'templates' di direktori yang sama dengan app.py
    # dan di dalamnya ada file 'index.html'
    return render_template('index.html')

# --- Endpoint API untuk Ringkasan ---
@app.route('/summarize', methods=['POST'])
def summarize_text_endpoint():
    if NLP_MODEL is None or TOKENIZER is None:
        return jsonify({"error": "Model or tokenizer not loaded. Please check server logs."}), 500

    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    text_to_summarize = data.get('text')

    if not text_to_summarize or not text_to_summarize.strip():
        return jsonify({"error": "No 'text' field found in request or text is empty."}), 400

    try:
        encoded_input = tokenize_text_bert(text_to_summarize, TOKENIZER, max_length=512)
        
        input_ids = torch.tensor([encoded_input['input_ids']]).to('cpu')
        attention_mask = torch.tensor([encoded_input['attention_mask']]).to('cpu')
        token_type_ids = torch.tensor([encoded_input['token_type_ids']]).to('cpu')

        with torch.no_grad():
            outputs = NLP_MODEL(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            logits = outputs['logits']
            probabilities = torch.softmax(logits, dim=-1)
            prediction_scores = probabilities[0, :, 1].cpu().numpy()

        selected_sentences, sentence_scores = postprocess_summary_prediction(
            prediction_scores,
            encoded_input,
            threshold=0.5,
            top_k=3
        )

        summary_text = ' '.join(selected_sentences)

        return jsonify({"summary": summary_text, "sentence_scores": sentence_scores, "raw_sentences": encoded_input['original_sentences']})

    except Exception as e:
        print(f"Error during summarization: {e}")
        return jsonify({"error": f"Summarization failed: {e}"}), 500

if __name__ == '__main__':
    # Untuk mode pengembangan, gunakan debug=True agar server otomatis reload
    app.run(debug=True, host='0.0.0.0', port=5000)