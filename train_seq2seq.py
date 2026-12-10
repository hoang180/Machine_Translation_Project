"""
Script: train_seq2seq.py
Phụ trách: Hoàng (Phần 2)
Chức năng: Huấn luyện mô hình Seq2seq LSTM + Attention (Luong/Bahdanau) cho bài toán Dịch máy Anh - Việt.
Tuân thủ 100% Interface Contract (Mục 6, 8, 9 của file Quy ước 01).
Hỗ trợ:
- Đọc cấu hình từ file YAML (configs/seq2seq_config.yaml)
- Chế độ nạp dữ liệu thật (từ data/dataset.py của Lê) HOẶC chế độ giả lập (--dummy) để test loop ngay
- Teacher Forcing decaying theo từng epoch
- Gradient Clipping chống exploding gradient
- Lưu Checkpoint best_model.pt theo chuẩn dictionary Mục 8.1
- Đồng bộ log chỉ số lên Weights & Biases (W&B)
"""

import os
import sys
import time
import math
import argparse
try:
    import yaml
except ImportError:
    yaml = None

# Giảm phân mảnh bộ nhớ CUDA với chuỗi có độ dài thay đổi (dynamic padding)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

# Thêm thư mục gốc vào path để import
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.common import (
    PAD_IDX,
    UNK_IDX,
    SOS_IDX,
    EOS_IDX,
    set_seed,
    get_dummy_batch,
)
from models.seq2seq import Seq2seqModel
from utils.beam_search import greedy_decode
from utils.loss import LabelSmoothingLoss


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình Seq2seq Anh - Việt (Hoàng - Phần 2)")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/seq2seq_config.yaml",
        help="Đường dẫn đến file cấu hình YAML",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Chạy ở chế độ dữ liệu giả lập (để test toàn bộ training pipeline khi chưa có data từ Lê)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Ghi đè số epoch trong file config",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Ghi đè batch size trong file config",
    )
    parser.add_argument(
        "--no_wandb",
        action="store_true",
        help="Tắt ghi log lên Weights & Biases",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        choices=["word", "bpe", "spm"],
        default=None,
        help="Ghi đè loại tokenizer ('word', 'bpe', 'spm')",
    )
    parser.add_argument(
        "--attention",
        type=str,
        choices=["luong", "bahdanau"],
        default=None,
        help="Ghi đè cơ chế attention ('luong', 'bahdanau')",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=None,
        help="Ghi đè thư mục lưu checkpoint",
    )
    parser.add_argument(
        "--input_feeding",
        action="store_true",
        help="Bật Input Feeding (Luong et al., 2015) cho LSTM Decoder",
    )
    parser.add_argument(
        "--label_smoothing",
        type=float,
        default=None,
        help="Hệ số Label Smoothing Loss (ví dụ 0.1; 0.0 = CrossEntropy chuẩn)",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        choices=["none", "plateau"],
        default=None,
        help="Bộ điều chỉnh learning rate ('none' hoặc 'plateau')",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Ghi đè độ dài chuỗi tối đa khi huấn luyện",
    )
    parser.add_argument(
        "--multi_gpu",
        action="store_true",
        help="Giữ tương thích CLI; khuyến nghị dùng torchrun --nproc_per_node=2 để chạy DDP đa GPU",
    )
    parser.add_argument(
        "--grad_accum_steps",
        type=int,
        default=None,
        help="Số bước tích lũy gradient trước khi optimizer.step()",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=None,
        help="In tiến độ sau mỗi N batch (ví dụ 200 khi chạy Kaggle tắt tqdm)",
    )
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """
    Đọc file cấu hình YAML. Nếu môi trường chưa cài PyYAML, tự động dùng fallback parser
    để không bị gián đoạn khi chạy trên máy local.
    """
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except ImportError:
        # Fallback parser nhẹ cho file YAML chuẩn 2 cấp độ
        config = {}
        cur_section = None
        with open(config_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                # Xử lý inline comment
                if "#" in line:
                    line = line.split("#")[0].strip()
                if line.endswith(":"):
                    cur_section = line[:-1].strip()
                    config[cur_section] = {}
                elif ":" in line and cur_section:
                    key, val = line.split(":", 1)
                    key = key.strip()
                    val = val.strip().strip('"').strip("'")
                    # Ép kiểu dữ liệu tự động
                    if val.lower() == "true":
                        val = True
                    elif val.lower() == "false":
                        val = False
                    elif val.isdigit():
                        val = int(val)
                    else:
                        try:
                            val = float(val)
                        except ValueError:
                            pass
                    config[cur_section][key] = val
        return config


def get_autocast(device_type: str, enabled: bool):
    """Hàm helper tương thích cả PyTorch 1.x và 2.x mà không bị warning deprecated."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def get_grad_scaler(device_type: str):
    """Hàm helper khởi tạo GradScaler chuẩn không bị warning."""
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device_type)
    return torch.cuda.amp.GradScaler()


def train_one_epoch(
    model: nn.Module,
    dataloader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    clip_grad: float,
    teacher_forcing_ratio: float,
    device: torch.device,
    tgt_vocab_size: int,
    scaler=None,
    grad_accum_steps: int = 1,
    log_interval: int = 0,
    is_main: bool = True,
) -> float:
    """
    Huấn luyện mô hình qua 1 epoch (hỗ trợ FP16 AMP, tích lũy gradient và DDP).
    """
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)
    use_amp = (scaler is not None) and (device.type == "cuda")
    grad_accum_steps = max(1, grad_accum_steps)
    disable_tqdm = (not is_main) or (os.environ.get("TQDM_DISABLE") == "1")

    optimizer.zero_grad(set_to_none=True)
    pbar = tqdm(dataloader, desc="Training", leave=False, disable=disable_tqdm)
    for step_idx, batch in enumerate(pbar, start=1):
        src = batch["src"].to(device, non_blocking=True)
        tgt = batch["tgt"].to(device, non_blocking=True)
        src_mask = batch["src_padding_mask"].to(device, non_blocking=True)
        src_lengths = batch.get("src_lengths", None)
        if src_lengths is not None:
            src_lengths = src_lengths.to(device, non_blocking=True)

        tgt_input = tgt[:, :-1]
        tgt_label = tgt[:, 1:]

        # Chạy Forward pass với Mixed Precision (FP16) trên GPU
        with get_autocast("cuda", enabled=use_amp):
            logits = model(
                src=src,
                tgt_input=tgt_input,
                src_mask=src_mask,
                src_lengths=src_lengths,
                teacher_forcing_ratio=teacher_forcing_ratio,
                return_attention=False,
            )

            loss = criterion(
                logits.reshape(-1, tgt_vocab_size),
                tgt_label.reshape(-1),
            )
            scaled_loss = loss / grad_accum_steps

        if use_amp:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        is_update_step = (step_idx % grad_accum_steps == 0) or (step_idx == num_batches)
        if is_update_step:
            if use_amp:
                if clip_grad > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
                scaler.step(optimizer)
                scaler.update()
            else:
                if clip_grad > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        loss_val = loss.item()
        total_loss += loss_val
        pbar.set_postfix({"loss": f"{loss_val:.4f}", "tf": f"{teacher_forcing_ratio:.2f}"})

        if log_interval > 0 and is_main and (step_idx % log_interval == 0 or step_idx == num_batches):
            print(
                f"  [Batch {step_idx:4d}/{num_batches:4d}] loss={loss_val:.4f} | tf={teacher_forcing_ratio:.2f}",
                flush=True,
            )

    return total_loss / max(1, num_batches)


def evaluate(
    model: nn.Module,
    dataloader,
    criterion: nn.Module,
    device: torch.device,
    tgt_vocab_size: int,
    ce_criterion: nn.Module = None,
) -> tuple[float, float]:
    """
    Đánh giá mô hình trên tập validation (PPL luôn tính theo Cross-Entropy chuẩn).
    """
    model.eval()
    total_loss = 0.0
    total_ce = 0.0
    num_batches = len(dataloader)
    use_amp = (device.type == "cuda")
    if ce_criterion is None:
        ce_criterion = criterion

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            src = batch["src"].to(device, non_blocking=True)
            tgt = batch["tgt"].to(device, non_blocking=True)
            src_mask = batch["src_padding_mask"].to(device, non_blocking=True)
            src_lengths = batch.get("src_lengths", None)
            if src_lengths is not None:
                src_lengths = src_lengths.to(device, non_blocking=True)

            tgt_input = tgt[:, :-1]
            tgt_label = tgt[:, 1:]

            with get_autocast("cuda", enabled=use_amp):
                logits = model(
                    src=src,
                    tgt_input=tgt_input,
                    src_mask=src_mask,
                    src_lengths=src_lengths,
                    teacher_forcing_ratio=0.0,
                    return_attention=False,
                )

                flat_logits = logits.reshape(-1, tgt_vocab_size)
                flat_label = tgt_label.reshape(-1)
                loss = criterion(flat_logits, flat_label)
                ce_loss = ce_criterion(flat_logits.float(), flat_label)
            total_loss += loss.item()
            total_ce += ce_loss.item()

    avg_loss = total_loss / max(1, num_batches)
    avg_ce = total_ce / max(1, num_batches)
    perplexity = math.exp(min(avg_ce, 100))
    return avg_loss, perplexity


class DummyDataLoader:
    """DataLoader giả lập để test vòng lặp huấn luyện độc lập."""

    def __init__(self, num_batches=10, batch_size=8, src_len=16, tgt_len=20, src_vocab=5000, tgt_vocab=5000):
        self.num_batches = num_batches
        self.batches = [
            get_dummy_batch(
                batch_size=batch_size,
                src_len=src_len,
                tgt_len=tgt_len,
                src_vocab_size=src_vocab,
                tgt_vocab_size=tgt_vocab,
            )
            for _ in range(num_batches)
        ]

    def __len__(self):
        return self.num_batches

    def __iter__(self):
        return iter(self.batches)


def main():
    args = parse_args()
    config = load_config(args.config)

    # Ghi đè cấu hình từ CLI nếu có
    if args.tokenizer is not None:
        config["tokenizer"]["type"] = args.tokenizer
    if args.attention is not None:
        config["model"]["attention_type"] = args.attention
    if args.save_dir is not None:
        config["training"]["save_dir"] = args.save_dir
    if args.input_feeding:
        config["model"]["use_input_feeding"] = True
    if args.label_smoothing is not None:
        config["training"]["label_smoothing"] = args.label_smoothing
    if args.lr_scheduler is not None:
        config["training"]["lr_scheduler"] = args.lr_scheduler
    if args.max_seq_len is not None:
        config["data"]["max_seq_len"] = args.max_seq_len
    if args.multi_gpu:
        config["experiment"]["multi_gpu"] = True

    # Đồng bộ tên run W&B theo quy ước Mục 8.2: seq2seq-<attention>-<tokenizer>
    if args.tokenizer is not None or args.attention is not None:
        attn_name = config["model"].get("attention_type", "luong")
        tok_name = config["tokenizer"].get("type", "word")
        config["experiment"]["name"] = f"seq2seq-{attn_name}-{tok_name}"

    # Khởi tạo môi trường DDP nếu chạy qua torchrun
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_ddp = world_size > 1
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = (rank == 0)

    if is_ddp:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device_name = config["experiment"].get("device", "cuda")
        device = torch.device("cuda" if torch.cuda.is_available() and device_name == "cuda" else "cpu")

    # 1. Cố định Seed để tái lập kết quả
    seed = config["experiment"].get("seed", 42)
    set_seed(seed)

    if is_main:
        print(f"\n[INFO] Thiết bị sử dụng: {device} | DDP World Size: {world_size}")

    try:
        _run_training(args, config, device, is_ddp, world_size, rank, local_rank, is_main)
    finally:
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


def _run_training(args, config, device, is_ddp, world_size, rank, local_rank, is_main):
    # 3. Quản lý Logging W&B (chỉ rank 0)
    use_wandb = (not args.no_wandb) and is_main
    wandb_run = None
    if use_wandb:
        try:
            import wandb
            if not os.environ.get("WANDB_API_KEY") and not os.path.exists(os.path.expanduser("~/.netrc")):
                os.environ["WANDB_MODE"] = "disabled"
                use_wandb = False
            else:
                project_name = config["experiment"].get("project", "btl-dl-translation-iwslt15")
                run_name = config["experiment"].get("name", "seq2seq-luong-baseline")
                wandb.init(
                    project=project_name,
                    name=run_name,
                    config=config,
                )
                wandb_run = wandb
                print(f"[INFO] Đã kết nối Weights & Biases (Project: {project_name}, Run: {run_name})")
        except Exception:
            use_wandb = False

    # 4. Chuẩn bị DataLoader (Dữ liệu thật hoặc Dữ liệu giả lập)
    src_vocab_size = config["tokenizer"].get("src_vocab_size", 25000)
    tgt_vocab_size = config["tokenizer"].get("tgt_vocab_size", 25000)
    batch_size = args.batch_size or config["data"].get("batch_size", 64)
    num_workers = int(config["data"].get("num_workers", 2))

    is_dummy_mode = args.dummy
    train_loader = None
    val_loader = None
    train_sampler = None

    if not is_dummy_mode:
        try:
            from data.dataset import build_dataloader, collate_fn

            train_loader = build_dataloader(
                src_file=config["data"]["train_src"],
                tgt_file=config["data"]["train_tgt"],
                tokenizer_type=config["tokenizer"]["type"],
                batch_size=batch_size,
                max_seq_len=config["data"].get("max_seq_len", 64),
                is_train=True,
                num_workers=num_workers,
            )
            if is_ddp:
                train_sampler = DistributedSampler(
                    train_loader.dataset,
                    num_replicas=world_size,
                    rank=rank,
                    shuffle=True,
                )
                train_loader = DataLoader(
                    train_loader.dataset,
                    batch_size=batch_size,
                    sampler=train_sampler,
                    collate_fn=collate_fn,
                    num_workers=num_workers,
                    pin_memory=True,
                )

            val_loader = build_dataloader(
                src_file=config["data"]["val_src"],
                tgt_file=config["data"]["val_tgt"],
                tokenizer_type=config["tokenizer"]["type"],
                batch_size=batch_size,
                max_seq_len=config["data"].get("max_seq_len", 64),
                is_train=False,
                num_workers=num_workers,
            )
            src_vocab_size = train_loader.dataset.src_tokenizer.vocab_size
            tgt_vocab_size = train_loader.dataset.tgt_tokenizer.vocab_size
            if is_main:
                print(
                    f"[INFO] Đã nạp DataLoader từ data/dataset.py! "
                    f"Vocab: En={src_vocab_size:,}, Vi={tgt_vocab_size:,} | batch_size/GPU={batch_size}"
                )
        except Exception as e:
            if is_main:
                print(f"[WARN] Chưa thể nạp dữ liệu thật ({e}).")
                print("[INFO] Tự động chuyển sang chế độ DUMMY DATA để test pipeline!")
            is_dummy_mode = True

    if is_dummy_mode:
        if is_main:
            print("[INFO] Đang chạy với Dummy DataLoader (15 batches train, 5 batches val)...")
        src_vocab_size = min(src_vocab_size, 1000)
        tgt_vocab_size = min(tgt_vocab_size, 1000)
        train_loader = DummyDataLoader(num_batches=15, batch_size=batch_size, src_vocab=src_vocab_size, tgt_vocab=tgt_vocab_size)
        val_loader = DummyDataLoader(num_batches=5, batch_size=batch_size, src_vocab=src_vocab_size, tgt_vocab=tgt_vocab_size)

    # 5. Khởi tạo Mô hình Seq2seq
    model_cfg = config["model"]
    use_input_feeding = bool(model_cfg.get("use_input_feeding", False))
    raw_model = Seq2seqModel(
        src_vocab_size=src_vocab_size,
        tgt_vocab_size=tgt_vocab_size,
        embed_size=model_cfg.get("embed_size", 256),
        enc_hidden_size=model_cfg.get("enc_hidden_size", 512),
        dec_hidden_size=model_cfg.get("dec_hidden_size", 512),
        num_layers=model_cfg.get("num_layers", 2),
        dropout=model_cfg.get("dropout", 0.3),
        pad_idx=PAD_IDX,
        attention_type=model_cfg.get("attention_type", "luong"),
        luong_method=model_cfg.get("luong_method", "general"),
        use_input_feeding=use_input_feeding,
    ).to(device)

    total_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    if is_main:
        print(f"[INFO] Input Feeding: {use_input_feeding} | Tổng số tham số: {total_params:,}")

    if is_ddp:
        model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank)
        if is_main:
            print(f"[INFO] Đã bật DistributedDataParallel (DDP) trên {world_size} GPUs!")
    else:
        model = raw_model
        if args.multi_gpu and device.type == "cuda" and torch.cuda.device_count() > 1 and is_main:
            print("[WARN] Để dùng cả 2 GPU T4 không bị OOM/nghẽn GIL, hãy khởi chạy bằng 'torchrun --standalone --nproc_per_node=2 train_seq2seq.py ...'")

    # 6. Khởi tạo Optimizer, LR Scheduler & Loss Criterion
    train_cfg = config["training"]
    lr = float(train_cfg.get("learning_rate", 0.001))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    lr_scheduler_type = str(train_cfg.get("lr_scheduler", "none")).lower()
    scheduler = None
    if lr_scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(train_cfg.get("lr_factor", 0.5)),
            patience=int(train_cfg.get("lr_patience", 4)),
            min_lr=float(train_cfg.get("min_lr", 1e-5)),
        )
        if is_main:
            print("[INFO] Đã bật LR Scheduler: ReduceLROnPlateau")

    label_smoothing = float(train_cfg.get("label_smoothing", 0.0))
    ce_criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
    if label_smoothing > 0.0:
        criterion = LabelSmoothingLoss(
            vocab_size=tgt_vocab_size,
            padding_idx=PAD_IDX,
            smoothing=label_smoothing,
        )
        if is_main:
            print(f"[INFO] Đã bật Label Smoothing Loss: smoothing={label_smoothing}")
    else:
        criterion = ce_criterion

    scaler = get_grad_scaler("cuda") if device.type == "cuda" else None
    if scaler and is_main:
        print("[INFO] Đã bật Automatic Mixed Precision (FP16 AMP)!")

    epochs = args.epochs or train_cfg.get("epochs", 15)
    clip_grad = float(train_cfg.get("clip_grad", 1.0))
    grad_accum_steps = int(args.grad_accum_steps or train_cfg.get("grad_accum_steps", 1))
    log_interval = int(args.log_interval if args.log_interval is not None else (200 if os.environ.get("TQDM_DISABLE") == "1" else 0))
    initial_tf = float(train_cfg.get("teacher_forcing_ratio", 0.5))
    tf_decay = float(train_cfg.get("teacher_forcing_decay", 0.02))
    min_tf = float(train_cfg.get("min_teacher_forcing", 0.2))

    save_dir = train_cfg.get("save_dir", "checkpoints/seq2seq")
    if is_main:
        os.makedirs(save_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(save_dir, "best_model.pt")

    best_val_loss = float("inf")
    patience = train_cfg.get("patience", 5)
    patience_counter = 0

    if is_main:
        print("\n" + "=" * 70)
        print(f"BẮT ĐẦU HUẤN LUYỆN SEQ2SEQ ({epochs} EPOCHS)")
        print("=" * 70)

    for epoch in range(1, epochs + 1):
        start_time = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        cur_tf_ratio = max(min_tf, initial_tf - (epoch - 1) * tf_decay)

        # 1. Train 1 epoch
        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            clip_grad=clip_grad,
            teacher_forcing_ratio=cur_tf_ratio,
            device=device,
            tgt_vocab_size=tgt_vocab_size,
            scaler=scaler,
            grad_accum_steps=grad_accum_steps,
            log_interval=log_interval,
            is_main=is_main,
        )
        if is_ddp:
            loss_t = torch.tensor([train_loss], device=device)
            dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
            train_loss = loss_t.item() / world_size

        # 2. Đánh giá Validation trên rank 0 rồi đồng bộ chỉ số sang các rank khác
        if is_main:
            val_loss, val_ppl = evaluate(
                model=raw_model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                tgt_vocab_size=tgt_vocab_size,
                ce_criterion=ce_criterion,
            )
            stats = torch.tensor([val_loss, val_ppl], device=device)
        else:
            stats = torch.zeros(2, device=device)

        if is_ddp:
            dist.broadcast(stats, src=0)
        val_loss, val_ppl = stats[0].item(), stats[1].item()

        if scheduler is not None:
            scheduler.step(val_loss)

        epoch_time = time.time() - start_time
        cur_lr = optimizer.param_groups[0]["lr"]

        if is_main:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Thời gian: {epoch_time:.1f}s | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val PPL: {val_ppl:.2f} | "
                f"LR: {cur_lr:.2e} | "
                f"TF: {cur_tf_ratio:.2f}",
                flush=True,
            )

            if use_wandb and wandb_run:
                wandb_run.log(
                    {
                        "train/loss": train_loss,
                        "train/lr": cur_lr,
                        "train/epoch_time_sec": epoch_time,
                        "train/teacher_forcing_ratio": cur_tf_ratio,
                        "val/loss": val_loss,
                        "val/perplexity": val_ppl,
                        "epoch": epoch,
                    }
                )

        # 4. Lưu Checkpoint (cả 2 rank đều kiểm tra cùng val_loss để dừng đồng bộ)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            if is_main:
                checkpoint = {
                    "model_type": "seq2seq",
                    "tokenizer_type": config["tokenizer"].get("type", "word"),
                    "epoch": epoch,
                    "model_state_dict": raw_model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_ppl": val_ppl,
                    "val_bleu": 0.0,
                    "config": config,
                    "src_vocab_size": src_vocab_size,
                    "tgt_vocab_size": tgt_vocab_size,
                }
                torch.save(checkpoint, best_checkpoint_path)
                print(f"  --> [SAVED] Đã lưu mô hình tốt nhất vào: {best_checkpoint_path}", flush=True)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if is_main:
                    print(f"\n[INFO] Dừng sớm (Early Stopping) sau {epoch} epochs vì val_loss không cải thiện trong {patience} epochs liên tiếp.")
                break

        # Dọn cache CUDA giữa các epoch để tránh phân mảnh bộ nhớ
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if is_main:
        print("\n" + "=" * 70)
        print(f"HUẤN LUYỆN HOÀN TẤT! File checkpoint tốt nhất: {best_checkpoint_path}")
        print("=" * 70)


if __name__ == "__main__":
    main()
