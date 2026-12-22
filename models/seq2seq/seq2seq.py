import random
import torch
import torch.nn as nn
from models.seq2seq.encoder import BiLSTMEncoder
from models.seq2seq.decoder import LSTMDecoder


class Seq2seqModel(nn.Module):
    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        embed_size: int = 256,
        enc_hidden_size: int = 512,
        dec_hidden_size: int = 512,
        num_layers: int = 2,
        dropout: float = 0.3,
        pad_idx: int = 0,
        attention_type: str = "luong",
        luong_method: str = "general",
        use_input_feeding: bool = False,
    ):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.pad_idx = pad_idx
        self.use_input_feeding = use_input_feeding

        self.encoder = BiLSTMEncoder(
            src_vocab_size=src_vocab_size,
            embed_size=embed_size,
            enc_hidden_size=enc_hidden_size,
            dec_hidden_size=dec_hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )

        enc_output_size = enc_hidden_size * 2
        self.decoder = LSTMDecoder(
            tgt_vocab_size=tgt_vocab_size,
            embed_size=embed_size,
            dec_hidden_size=dec_hidden_size,
            enc_output_size=enc_output_size,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
            attention_type=attention_type,
            luong_method=luong_method,
            use_input_feeding=use_input_feeding,
        )

    def _precompute_encoder_proj(self, encoder_outputs: torch.Tensor) -> torch.Tensor | None:
        if hasattr(self.decoder.attention, "linear_in"):
            return self.decoder.attention.linear_in(encoder_outputs)
        if hasattr(self.decoder.attention, "W_h"):
            return self.decoder.attention.W_h(encoder_outputs)
        return None

    def forward(
        self,
        src: torch.Tensor,
        tgt_input: torch.Tensor,
        src_mask: torch.Tensor = None,
        src_lengths: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.5,
        return_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        batch_size, tgt_len_minus_1 = tgt_input.size()
        encoder_outputs, (hidden, cell) = self.encoder(src, src_lengths=src_lengths)
        projected_enc = self._precompute_encoder_proj(encoder_outputs)

        all_logits_list = []
        all_attentions = [] if return_attention else None
        input_token = tgt_input[:, 0]
        prev_attn_hidden = None

        for t in range(tgt_len_minus_1):
            step_out = self.decoder.forward_step(
                input_token=input_token,
                hidden=hidden,
                cell=cell,
                encoder_outputs=encoder_outputs,
                src_mask=src_mask,
                projected_enc=projected_enc,
                prev_attn_hidden=prev_attn_hidden,
                return_attn_hidden=self.use_input_feeding,
            )
            if self.use_input_feeding:
                step_logits, hidden, cell, step_attn, prev_attn_hidden = step_out
            else:
                step_logits, hidden, cell, step_attn = step_out

            all_logits_list.append(step_logits)
            if return_attention:
                all_attentions.append(step_attn)

            is_teacher_force = random.random() < teacher_forcing_ratio
            top1 = step_logits.argmax(dim=-1)
            if t + 1 < tgt_len_minus_1:
                input_token = tgt_input[:, t + 1] if is_teacher_force else top1

        all_logits = torch.stack(all_logits_list, dim=1)

        if return_attention:
            attn_weights = torch.stack(all_attentions, dim=1)
            attn_weights = attn_weights.unsqueeze(1)
            return all_logits, attn_weights

        return all_logits

    def encode(self, src: torch.Tensor, src_mask: torch.Tensor = None) -> dict:
        encoder_outputs, (init_hidden, init_cell) = self.encoder(src)
        projected_enc = self._precompute_encoder_proj(encoder_outputs)
        return {
            "encoder_outputs": encoder_outputs,
            "projected_enc": projected_enc,
            "hidden": init_hidden,
            "cell": init_cell,
            "src_mask": src_mask,
            "prev_attn_hidden": None,
        }

    def decode_step(
        self,
        tgt_seq: torch.Tensor,
        encoder_state: dict,
        return_attention: bool = False,
    ) -> tuple[torch.Tensor, dict, torch.Tensor | None]:
        last_token = tgt_seq[:, -1]
        encoder_outputs = encoder_state["encoder_outputs"]
        projected_enc = encoder_state.get("projected_enc", None)
        hidden = encoder_state["hidden"]
        cell = encoder_state["cell"]
        src_mask = encoder_state.get("src_mask", None)
        prev_attn_hidden = encoder_state.get("prev_attn_hidden", None)

        step_out = self.decoder.forward_step(
            input_token=last_token,
            hidden=hidden,
            cell=cell,
            encoder_outputs=encoder_outputs,
            src_mask=src_mask,
            projected_enc=projected_enc,
            prev_attn_hidden=prev_attn_hidden,
            return_attn_hidden=self.use_input_feeding,
        )
        if self.use_input_feeding:
            step_logits, new_hidden, new_cell, step_attn, new_attn_hidden = step_out
        else:
            step_logits, new_hidden, new_cell, step_attn = step_out
            new_attn_hidden = None

        updated_state = {
            "encoder_outputs": encoder_outputs,
            "projected_enc": projected_enc,
            "hidden": new_hidden,
            "cell": new_cell,
            "src_mask": src_mask,
            "prev_attn_hidden": new_attn_hidden,
        }

        formatted_attn = step_attn.unsqueeze(1) if (return_attention and step_attn is not None) else None
        return step_logits, updated_state, formatted_attn
