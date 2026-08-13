"""
STEP 3: Model
--------------
Same architecture as your ma'am's skeleton (BiLSTMClassifier), now
initialized with pretrained embeddings instead of random weights.
Do NOT apply Softmax before the output -- nn.CrossEntropyLoss already
applies log-softmax internally.
"""

import numpy as np
import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, num_classes,
                 pretrained_embeddings=None, freeze_embeddings=False):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)

        if pretrained_embeddings is not None:
            weights = torch.tensor(pretrained_embeddings, dtype=torch.float)
            self.embedding.weight.data.copy_(weights)

        if freeze_embeddings:
            self.embedding.weight.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=emb_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2 * 3)
        self.dropout = nn.Dropout(0.3)
        # last-hidden (fwd+bwd) concatenated with mean-pool AND max-pool over
        # every timestep -> the classifier sees "how it ended" AND "what
        # showed up anywhere in the title". Big help for short, keyword-driven
        # titles like these (a single word like "bitcoin" or "senator" can
        # decide the class, and it might not be the last word).
        self.fc = nn.Linear(hidden_dim * 2 * 3, num_classes)

    def forward(self, input_ids, lengths=None):
        x = self.embedding(input_ids)

        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            packed_out, (hidden, cell) = self.lstm(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
            # mask out pad positions before pooling
            mask = (input_ids != 0).unsqueeze(-1).float()[:, : output.size(1), :]
        else:
            output, (hidden, cell) = self.lstm(x)
            mask = torch.ones(output.size(0), output.size(1), 1, device=output.device)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        last_hidden = torch.cat((forward_hidden, backward_hidden), dim=1)

        masked_output = output * mask
        mean_pool = masked_output.sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        max_pool = masked_output.masked_fill(mask == 0, -1e4).max(dim=1).values

        combined = torch.cat((last_hidden, mean_pool, max_pool), dim=1)
        combined = self.layer_norm(combined)
        return self.fc(self.dropout(combined))