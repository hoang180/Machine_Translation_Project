import torch
import torch.nn.functional as F
from utils.common import SOS_IDX, EOS_IDX


def greedy_decode(
    model,
    src_tensor: torch.Tensor,
    src_mask: torch.Tensor = None,
    max_len: int = 60,
    sos_idx: int = SOS_IDX,
    eos_idx: int = EOS_IDX,
    repetition_penalty: float = 1.0,
    device: str = "cpu",
) -> tuple[list[int], torch.Tensor | None]:
    model.eval()
    src_tensor = src_tensor.to(device)
    if src_mask is not None:
        src_mask = src_mask.to(device)

    with torch.no_grad():
        encoder_state = model.encode(src_tensor, src_mask=src_mask)

        cur_seq = torch.tensor([[sos_idx]], dtype=torch.long, device=device)
        pred_tokens = []
        attentions = []

        for _ in range(max_len):
            next_logits, encoder_state, step_attn = model.decode_step(
                tgt_seq=cur_seq,
                encoder_state=encoder_state,
                return_attention=True,
            )

            if repetition_penalty > 1.0:
                for prev_tok in set(pred_tokens):
                    if next_logits[0, prev_tok] > 0:
                        next_logits[0, prev_tok] /= repetition_penalty
                    else:
                        next_logits[0, prev_tok] *= repetition_penalty

            next_token = next_logits.argmax(dim=-1).item()

            if step_attn is not None:
                attentions.append(step_attn.squeeze(0).cpu())

            if next_token == eos_idx:
                break

            pred_tokens.append(next_token)

            next_token_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
            cur_seq = torch.cat([cur_seq, next_token_tensor], dim=1)

        if len(attentions) > 0 and len(pred_tokens) > 0:
            attn_list = attentions[: len(pred_tokens)]
            attn_matrix = torch.stack(attn_list, dim=1)
        else:
            attn_matrix = None

    return pred_tokens, attn_matrix


def beam_search_decode(
    model,
    src_tensor: torch.Tensor,
    src_mask: torch.Tensor = None,
    beam_size: int = 4,
    max_len: int = 60,
    alpha: float = 0.6,
    repetition_penalty: float = 1.0,
    sos_idx: int = SOS_IDX,
    eos_idx: int = EOS_IDX,
    device: str = "cpu",
) -> tuple[list[int], torch.Tensor | None]:
    model.eval()
    src_tensor = src_tensor.to(device)
    if src_mask is not None:
        src_mask = src_mask.to(device)

    with torch.no_grad():
        encoder_state = model.encode(src_tensor, src_mask=src_mask)

        beams = [
            (
                0.0,
                [sos_idx],
                encoder_state,
                [],
            )
        ]

        completed_beams = []

        for step in range(max_len):
            new_candidates = []

            for cum_log_prob, tokens, state, attns in beams:
                if tokens[-1] == eos_idx:
                    completed_beams.append((cum_log_prob, tokens, attns))
                    continue

                tgt_seq = torch.tensor([tokens], dtype=torch.long, device=device)

                step_logits, new_state, step_attn = model.decode_step(
                    tgt_seq=tgt_seq,
                    encoder_state=state,
                    return_attention=True,
                )

                if repetition_penalty > 1.0:
                    for prev_tok in set(tokens[1:]):
                        if step_logits[0, prev_tok] > 0:
                            step_logits[0, prev_tok] /= repetition_penalty
                        else:
                            step_logits[0, prev_tok] *= repetition_penalty

                log_probs = F.log_softmax(step_logits, dim=-1).squeeze(0)
                topk_log_probs, topk_indices = torch.topk(log_probs, k=beam_size)

                for k in range(beam_size):
                    token_id = topk_indices[k].item()
                    token_log_prob = topk_log_probs[k].item()

                    new_cum_log_prob = cum_log_prob + token_log_prob
                    new_tokens = tokens + [token_id]

                    new_attns = list(attns)
                    if step_attn is not None:
                        new_attns.append(step_attn.squeeze(0).cpu())

                    new_candidates.append(
                        (new_cum_log_prob, new_tokens, new_state, new_attns)
                    )

            if not new_candidates:
                break

            new_candidates.sort(key=lambda x: x[0], reverse=True)
            beams = new_candidates[:beam_size]

            if len(completed_beams) >= beam_size:
                break

        if len(completed_beams) == 0:
            for cum_log_prob, tokens, _, attns in beams:
                completed_beams.append((cum_log_prob, tokens, attns))

        best_score = -float("inf")
        best_hypothesis = []
        best_attns = []

        for cum_log_prob, tokens, attns in completed_beams:
            hyp_len = max(1, len(tokens) - 1)
            length_penalty = ((5.0 + hyp_len) / 6.0) ** alpha
            normalized_score = cum_log_prob / length_penalty

            if normalized_score > best_score:
                best_score = normalized_score
                best_hypothesis = tokens
                best_attns = attns

        cleaned_tokens = [t for t in best_hypothesis if t not in (sos_idx, eos_idx)]

        if len(best_attns) > 0 and len(cleaned_tokens) > 0:
            attn_list = best_attns[: len(cleaned_tokens)]
            attn_matrix = torch.stack(attn_list, dim=1)
        else:
            attn_matrix = None

    return cleaned_tokens, attn_matrix
