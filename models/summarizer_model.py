# models/summarizer_model.py
import torch
import torch.nn as nn
from transformers import AutoModel

class EnhancedExtractiveSum(nn.Module):
    def __init__(self, model_name='bert-base-multilingual-cased', num_labels=2, model_type='bert'):
        super(EnhancedExtractiveSum, self).__init__()

        self.model_type = model_type
        self.encoder = AutoModel.from_pretrained(model_name)

        self.dropout = nn.Dropout(0.1)

        hidden_size = self.encoder.config.hidden_size
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_labels)
        )

        self.sentence_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        sequence_output = outputs.last_hidden_state

        # Pastikan key_padding_mask memiliki tipe data yang benar
        # `~attention_mask.bool()` akan menghasilkan boolean tensor, yang diharapkan oleh MultiheadAttention
        attended_output, _ = self.sentence_attention(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=~attention_mask.bool()
        )

        combined_output = sequence_output + attended_output
        combined_output = self.dropout(combined_output)
        logits = self.classifier(combined_output)

        if labels is not None:
            loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
            loss = loss_fct(logits.view(-1, 2), labels.view(-1))
            return {'loss': loss, 'logits': logits}

        return {'logits': logits}