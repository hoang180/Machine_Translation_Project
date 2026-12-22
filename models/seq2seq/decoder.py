import torch
import torch.nn as nn
from models.seq2seq.attention import LuongAttention, BahdanauAttention

class LSTMDecoder(nn.Module):

    def __init__(
        self,
        tgt_vocab_size: int,
        embed_size: int = 256,
        dec_hidden_size: int = 512,
        enc_output_size: int = 1024,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        attention_type: str = "luong",
        luong_method: str = "general",
    ):
        super().__init__()
        self.tgt_vocab_size = tgt_vocab_size
        self.embed_size = embed_size
        self.dec_hidden_size = dec_hidden_size
        self.enc_output_size = enc_output_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=tgt_vocab_size,
            embedding_dim=embed_size,
            padding_idx=pad_idx,
        )

        self.dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=dec_hidden_size,
            num_layers=num_layers,
            bidirectional=False,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        if attention_type.lower() == "luong":
            self.attention = LuongAttention(
                dec_hidden_size=dec_hidden_size,
                enc_output_size=enc_output_size,
                method=luong_method,
            )
        elif attention_type.lower() == "bahdanau":
            self.attention = BahdanauAttention(
                dec_hidden_size=dec_hidden_size,
                enc_output_size=enc_output_size,
            )
        else:
            raise ValueError(f"Không hỗ trợ attention_type: {attention_type}. Chọn 'luong' hoặc 'bahdanau'.")

        self.fc_concat = nn.Linear(dec_hidden_size + enc_output_size, dec_hidden_size)

        self.classifier = nn.Linear(dec_hidden_size, tgt_vocab_size)

    def forward_step(
        self,
        input_token: torch.Tensor,
        hidden: torch.Tensor,
        cell: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor = None,
        projected_enc: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if input_token.dim() == 1:
            input_token = input_token.unsqueeze(1)

        embedded = self.dropout(self.embedding(input_token))

        rnn_out, (hidden, cell) = self.lstm(embedded, (hidden, cell))

        cur_hidden = hidden[-1]

        context, step_attn = self.attention(
            dec_hidden=cur_hidden,
            encoder_outputs=encoder_outputs,
            src_mask=src_mask,
            projected_enc=projected_enc,
        )

        cat_features = torch.cat([cur_hidden, context], dim=1)

        attentional_hidden = torch.tanh(self.fc_concat(cat_features))
        attentional_hidden = self.dropout(attentional_hidden)

        step_logits = self.classifier(attentional_hidden)

        return step_logits, hidden, cell, step_attn

