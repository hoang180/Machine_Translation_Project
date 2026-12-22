import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class BiLSTMEncoder(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        embed_size: int = 256,
        enc_hidden_size: int = 512,
        dec_hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.embed_size = embed_size
        self.enc_hidden_size = enc_hidden_size
        self.dec_hidden_size = dec_hidden_size
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        self.embedding = nn.Embedding(
            num_embeddings=src_vocab_size,
            embedding_dim=embed_size,
            padding_idx=pad_idx,
        )
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=enc_hidden_size,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.bridge_hidden = nn.Linear(enc_hidden_size * 2, dec_hidden_size)
        self.bridge_cell = nn.Linear(enc_hidden_size * 2, dec_hidden_size)

    def forward(
        self,
        src: torch.Tensor,
        src_lengths: torch.Tensor = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        batch_size, src_len = src.size()
        embedded = self.dropout(self.embedding(src))
        self.lstm.flatten_parameters()

        if src_lengths is not None:
            lengths_cpu = src_lengths.cpu()
            packed_embedded = pack_padded_sequence(
                embedded,
                lengths=lengths_cpu,
                batch_first=True,
                enforce_sorted=False,
            )
            packed_outputs, (hidden, cell) = self.lstm(packed_embedded)
            encoder_outputs, _ = pad_packed_sequence(
                packed_outputs,
                batch_first=True,
                total_length=src_len,
            )
        else:
            encoder_outputs, (hidden, cell) = self.lstm(embedded)

        init_h_list = []
        init_c_list = []
        for l in range(self.num_layers):
            h_fwd = hidden[2 * l]
            h_bwd = hidden[2 * l + 1]
            h_cat = torch.cat([h_fwd, h_bwd], dim=1)
            init_h = torch.tanh(self.bridge_hidden(h_cat))
            init_h_list.append(init_h)

            c_fwd = cell[2 * l]
            c_bwd = cell[2 * l + 1]
            c_cat = torch.cat([c_fwd, c_bwd], dim=1)
            init_c = torch.tanh(self.bridge_cell(c_cat))
            init_c_list.append(init_c)

        init_dec_hidden = torch.stack(init_h_list, dim=0)
        init_dec_cell = torch.stack(init_c_list, dim=0)

        return encoder_outputs, (init_dec_hidden, init_dec_cell)
