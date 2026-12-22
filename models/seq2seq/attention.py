import torch
import torch.nn as nn
import torch.nn.functional as F


class LuongAttention(nn.Module):
    def __init__(
        self,
        dec_hidden_size: int,
        enc_output_size: int,
        method: str = "general",
    ):
        super().__init__()
        self.method = method.lower()
        self.dec_hidden_size = dec_hidden_size
        self.enc_output_size = enc_output_size

        if self.method == "general":
            self.linear_in = nn.Linear(enc_output_size, dec_hidden_size, bias=False)
        elif self.method == "concat":
            self.linear_in = nn.Linear(dec_hidden_size + enc_output_size, dec_hidden_size, bias=False)
            self.v = nn.Linear(dec_hidden_size, 1, bias=False)
        elif self.method == "dot":
            assert dec_hidden_size == enc_output_size, (
                f"Luong 'dot' method yêu cầu dec_hidden_size ({dec_hidden_size}) "
                f"phải bằng enc_output_size ({enc_output_size})."
            )
        else:
            raise ValueError(f"Phương thức Luong Attention không hợp lệ: {method}. Chọn 'general', 'dot' hoặc 'concat'.")

    def forward(
        self,
        dec_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor = None,
        projected_enc: torch.Tensor = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, src_len, _ = encoder_outputs.size()

        if self.method == "dot":
            dec_hidden_expanded = dec_hidden.unsqueeze(1)
            scores = torch.bmm(dec_hidden_expanded, encoder_outputs.transpose(1, 2)).squeeze(1)
        elif self.method == "general":
            if projected_enc is None:
                projected_enc = self.linear_in(encoder_outputs)
            scores = torch.bmm(dec_hidden.unsqueeze(1), projected_enc.transpose(1, 2)).squeeze(1)
        elif self.method == "concat":
            dec_hidden_expanded = dec_hidden.unsqueeze(1).expand(-1, src_len, -1)
            cat_features = torch.cat([dec_hidden_expanded, encoder_outputs], dim=-1)
            energy = torch.tanh(self.linear_in(cat_features))
            scores = self.v(energy).squeeze(-1)

        if src_mask is not None:
            mask_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
            scores = scores.masked_fill(src_mask, mask_val)

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)

        return context, attn_weights


class BahdanauAttention(nn.Module):
    def __init__(
        self,
        dec_hidden_size: int,
        enc_output_size: int,
        attn_hidden_size: int = None,
    ):
        super().__init__()
        if attn_hidden_size is None:
            attn_hidden_size = dec_hidden_size

        self.W_s = nn.Linear(dec_hidden_size, attn_hidden_size, bias=False)
        self.W_h = nn.Linear(enc_output_size, attn_hidden_size, bias=False)
        self.v = nn.Linear(attn_hidden_size, 1, bias=False)

    def forward(
        self,
        dec_hidden: torch.Tensor,
        encoder_outputs: torch.Tensor,
        src_mask: torch.Tensor = None,
        projected_enc: torch.Tensor = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        proj_s = self.W_s(dec_hidden).unsqueeze(1)
        proj_h = projected_enc if projected_enc is not None else self.W_h(encoder_outputs)
        energy = torch.tanh(proj_s + proj_h)
        scores = self.v(energy).squeeze(-1)

        if src_mask is not None:
            mask_val = -1e4 if scores.dtype in (torch.float16, torch.bfloat16) else -1e9
            scores = scores.masked_fill(src_mask, mask_val)

        attn_weights = F.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs).squeeze(1)

        return context, attn_weights
