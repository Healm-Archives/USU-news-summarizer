# utils/preprocessing.py
import re
from transformers import AutoTokenizer
import torch

_tokenizer = None # Variabel global untuk menyimpan instance tokenizer

def init_tokenizer(model_name='bert-base-multilingual-cased'):
    """Inisialisasi tokenizer sekali saja."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        print(f"Tokenizer {model_name} initialized.")
    return _tokenizer

def enhanced_sentence_split(text):
    """Enhanced sentence splitting for Indonesian text from your code."""
    abbreviations = ['Dr.', 'Prof.', 'Ir.', 'S.H.', 'S.E.', 'dll.', 'dsb.', 'dst.', 'Rp.']

    temp_text = text
    for abbr in abbreviations:
        temp_text = temp_text.replace(abbr, abbr.replace('.', '<!DOT!>'))

    sentences = re.split(r'[.!?]+(?:\s+|$)', temp_text)
    sentences = [s.replace('<!DOT!>', '.').strip() for s in sentences if s.strip()]

    return sentences

def tokenize_text_bert(text, tokenizer, max_length):
    """Tokenize text for BERT models with sentence mapping from your code."""
    sentences = enhanced_sentence_split(text)

    tokens = ['[CLS]']
    sentence_map = [-1]  # -1 for special tokens

    for i, sentence in enumerate(sentences):
        sent_tokens = tokenizer.tokenize(sentence)
        if len(tokens) + len(sent_tokens) + 1 > max_length - 1:
            break
        tokens.extend(sent_tokens)
        sentence_map.extend([i] * len(sent_tokens))

    tokens.append('[SEP]')
    sentence_map.append(-1)

    input_ids = tokenizer.convert_tokens_to_ids(tokens)
    attention_mask = [1] * len(input_ids)
    token_type_ids = [0] * len(input_ids)

    # Pad
    padding_length = max_length - len(input_ids)
    input_ids += [tokenizer.pad_token_id] * padding_length
    attention_mask += [0] * padding_length
    token_type_ids += [0] * padding_length
    sentence_map += [-1] * padding_length

    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'token_type_ids': token_type_ids,
        'sentence_map': sentence_map,
        'original_sentences': sentences # Tambahkan ini agar bisa digunakan di postprocessing
    }