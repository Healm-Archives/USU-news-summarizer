# utils/postprocessing.py
import torch
import numpy as np

def aggregate_token_scores_to_sentences(predictions, sentence_map, num_sentences):
    """Aggregate token-level predictions to sentence-level scores from your code."""
    sentence_scores = {}
    sentence_counts = {}

    for token_idx, sent_idx in enumerate(sentence_map):
        if sent_idx >= 0 and sent_idx < num_sentences:  # Valid sentence index
            if sent_idx not in sentence_scores:
                sentence_scores[sent_idx] = 0.0
                sentence_counts[sent_idx] = 0

            sentence_scores[sent_idx] += predictions[token_idx]
            sentence_counts[sent_idx] += 1

    # Calculate average scores
    for sent_idx in sentence_scores:
        if sentence_counts[sent_idx] > 0:
            sentence_scores[sent_idx] /= sentence_counts[sent_idx]

    return sentence_scores

def postprocess_summary_prediction(
    probabilities: np.ndarray,
    encoded_output: dict, # Hasil dari tokenize_text_bert
    threshold: float = 0.5,
    top_k: int = 3
):
    """
    Memilih kalimat-kalimat untuk ringkasan berdasarkan skor.
    Mengadaptasi logika dari predict_enhanced_summary Anda.
    """
    original_sentences = encoded_output['original_sentences']
    sentence_map = encoded_output['sentence_map']
    num_original_sentences = len(original_sentences)

    if not original_sentences:
        return [], {}

    sentence_scores_raw = aggregate_token_scores_to_sentences(
        probabilities, sentence_map, num_original_sentences
    )

    # Convert sentence_scores_raw to a sorted list of (index, score) tuples
    sentence_scores_list = sorted(sentence_scores_raw.items(), key=lambda item: item[1], reverse=True)

    selected_sentences = []

    # Strategy 1: Threshold-based selection
    threshold_selected_indices = [
        idx for idx, score in sentence_scores_list
        if score > threshold and idx < num_original_sentences
    ]

    # Strategy 2: Top-k selection
    top_k_indices = [idx for idx, score in sentence_scores_list[:top_k] if idx < num_original_sentences]

    # Use threshold-based if it gives reasonable results and not too many sentences
    if len(threshold_selected_indices) > 0 and len(threshold_selected_indices) <= num_original_sentences * 0.7:
        final_selected_indices = sorted(threshold_selected_indices)
    else:
        final_selected_indices = sorted(top_k_indices)

    selected_sentences = [original_sentences[i] for i in final_selected_indices]
    
    # Mengembalikan skor dalam format yang lebih mudah dibaca (misal, dict)
    sentence_scores_display = {
        f"Sentence {idx+1}": float(score) for idx, score in sentence_scores_list
    }

    return selected_sentences, sentence_scores_display