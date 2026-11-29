# 🇻🇳🇬🇧 BÀI TẬP LỚN MÔN HỌC SÂU (DEEP LEARNING)
## Đề tài 8: Dịch máy Anh – Việt (Seq2seq Attention & Transformer)

Báo cáo nghiên cứu và cài đặt thực nghiệm so sánh hai kiến trúc dịch máy kinh điển tự cài đặt từ đầu (**Seq2seq BiLSTM + Attention** và **Vanilla Transformer from Scratch**), đối chiếu với mốc tham chiếu Pretrained SOTA (**`VietAI/envit5-translation`**) trên tập ngữ liệu **`IWSLT'15 En–Vi`**.

---

## 👥 THÀNH VIÊN NHÓM THỰC HIỆN

| Họ và tên | Vai trò chính |
| :--- | :--- |
| **Lê** | Phần 1: Dữ liệu, Tokenizer (Word/BPE/SPM), Pretrained Reference (`EnViT5`), `eval.py` & Visualize Attention |
| **Nguyễn Minh Hoàng** | Phần 2: Mô hình Seq2seq BiLSTM + Attention (Luong/Bahdanau), Beam Search Decoding, `demo.py` & Error Analysis |
| **Sơn (Nhóm trưởng)** | Phần 3: Mô hình Vanilla Transformer from Scratch, Noam Scheduler, Label Smoothing, Ablation Study & Báo cáo ACL |

---

## 📁 CẤU TRÚC THƯ MỤC DỰ ÁN

```text
Machine_Translation_Project/
├── configs/                     # Cấu hình siêu tham số (seq2seq_config.yaml, transformer_config.yaml)
├── data/                        # Tải, tiền xử lý IWSLT'15 & PyTorch Dataset (download_data.py, preprocess.py, dataset.py)
├── custom_tokenizers/           # 3 bộ tách từ: Word-level, BPE (HuggingFace), SentencePiece (Unigram)
├── models/
│   ├── seq2seq/                 # Tự cài đặt Seq2seq BiLSTM (Encoder, Decoder, Luong & Bahdanau Attention)
│   └── transformer/             # Tự cài đặt Vanilla Transformer (PE, Multi-Head Attention, FFN, Encoder/Decoder)
├── utils/                       # Module dùng chung (common.py, metrics.py, beam_search.py, loss.py, lr_scheduler.py, visualize.py)
├── pretrained/                  # Script đánh giá mốc tham chiếu VietAI/envit5-translation (eval_envit5.py)
├── notebooks/                   # Notebooks huấn luyện & trực quan hóa trên Google Colab / Kaggle
│   ├── 01_train_seq2seq.ipynb
│   ├── 02_train_transformer.ipynb
│   ├── 03_visualize_attention.ipynb
│   ├── 04_transformer_ablation_and_tokenizers.ipynb
│   └── 05_seq2seq_experiments_kaggle.ipynb
├── tests/                       # Unit tests kiểm tra shape, mask & contract giao tiếp
├── train_seq2seq.py             # Script huấn luyện Seq2seq (hỗ trợ Luong/Bahdanau, Word/BPE/SPM)
├── train_transformer.py         # Script huấn luyện Transformer (Noam LR, Label Smoothing, Ablation flags)
├── eval.py                      # Script đánh giá SacreBLEU thống nhất trên tập test tst2013
├── error_analysis.py            # Phân tích lỗi theo độ dài câu, benchmark Greedy vs Beam & tìm lỗi điển hình
├── demo.py                      # Demo dịch tương tác CLI + xuất Attention Heatmap
├── requirements.txt             # Danh sách thư viện phụ thuộc (đã pin transformers<5.0.0)
└── README.md
```

---

## ⚡ HƯỚNG DẪN CÀI ĐẶT & TÁI LẬP KẾT QUẢ (QUICKSTART)

### 1. Cài đặt môi trường
Khuyến nghị sử dụng Python 3.10 hoặc 3.11:
```bash
git clone https://github.com/hoang180/Machine_Translation_Project.git
cd Machine_Translation_Project
pip install -r requirements.txt
```

### 2. Tải & Tiền xử lý dữ liệu IWSLT'15 En–Vi
Sau khi làm sạch, chuẩn hóa Unicode NFC và lọc cặp câu (`data/preprocess.py`), bộ dữ liệu gồm **130,824** cặp train, **1,553** cặp validation (`tst2012`) và **1,268** cặp test (`tst2013`):
```bash
python data/download_data.py
python data/preprocess.py

# Huấn luyện 3 bộ Tokenizer (Word, BPE, SentencePiece)
python custom_tokenizers/train_word.py
python custom_tokenizers/train_bpe.py
python custom_tokenizers/train_spm.py
```

### 3. Huấn luyện Mô hình
```bash
# Seq2seq BiLSTM + Luong Attention (BPE)
python train_seq2seq.py --config configs/seq2seq_config.yaml --tokenizer bpe --attention_type luong

# Seq2seq BiLSTM + Bahdanau Attention (BPE)
python train_seq2seq.py --config configs/seq2seq_config.yaml --tokenizer bpe --attention_type bahdanau

# Vanilla Transformer Base (N=4, H=8, d_model=256, d_ff=1024, BPE)
python train_transformer.py --config configs/transformer_config.yaml --tokenizer bpe
```
*(Để chạy thử nhanh kiểm tra pipeline không cần GPU, thêm cờ `--dummy --epochs 2`.)*

### 4. Đánh giá SacreBLEU, Phân tích lỗi & Demo
```bash
# Đánh giá SacreBLEU chuẩn trên tập test tst2013 (Beam Search k=4, alpha=0.6)
python eval.py --checkpoint checkpoints/transformer_bpe_base.pt --beam_size 4 --alpha 0.6

# Đánh giá mốc tham chiếu Pretrained EnViT5
python pretrained/eval_envit5.py --model_name VietAI/envit5-translation

# Phân tích lỗi theo độ dài câu & Benchmark tốc độ giải mã
python error_analysis.py --checkpoint checkpoints/transformer_bpe_base.pt --output_dir results/error_analysis_transformer_bpe

# Demo dịch tương tác & xuất Attention Heatmap
python demo.py --checkpoint checkpoints/transformer_bpe_base.pt --save_attn results/demo_attention
```

---

## 📊 KẾT QUẢ THỰC NGHIỆM CHÍNH (`IWSLT'15 tst2013` — 1,268 câu)

### 1. So sánh Tổng thể các Kiến trúc (Main Results)

| Mô hình | Tokenizer | Số tham số | Best Ep | Val PPL | Test SacreBLEU (`rep=1.0`) | Test SacreBLEU (`rep=1.2`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seq2seq BiLSTM + Luong Attn | Word (`25k/11.8k`) | 31.00M | 15 | 94.41 | 11.47 | 12.94 |
| Seq2seq BiLSTM + Luong Attn | SPM (`16k/13.1k`) | 29.62M | 15 | 123.52 | 11.27 | 12.56 |
| Seq2seq BiLSTM + Luong Attn | BPE (`16k`) | 31.89M | 15 | 115.39 | 12.44 | 13.48 |
| Seq2seq BiLSTM + Bahdanau Attn | BPE (`16k`) | 32.16M | 14 | 119.63 | 13.75 | 14.81 |
| Vanilla Transformer (`N=4, H=8`) | Word (`25k/11.8k`) | 19.85M | 12 | 10.29 | 24.47 | — |
| Vanilla Transformer (`N=4, H=8`, Base) | BPE (`16k`) | 19.68M | 13 | 12.01 | 26.71 | 26.36 |
| Vanilla Transformer (`N=4, H=8`) | SPM (`16k/13.1k`) | 19.68M | 12 | 11.81 | 26.85 | — |
| **Vanilla Transformer (`N=4, H=4`, Best Scratch)** | **BPE (`16k`)** | **19.68M** | **15** | **12.06** | **27.06** | — |
| *VietAI/envit5-translation (Pretrained Ref)* | *SentencePiece* | *~275M* | *Pretrained* | *—* | ***38.39*** | *—* |

> **Lưu ý về tham số giải mã (`repetition_penalty`):** Tất cả điểm BLEU ở cột chính được đo thống nhất bằng `eval.py` với Beam Search `k=4, alpha=0.6, repetition_penalty=1.0`. Riêng script `error_analysis.py` dùng mặc định `repetition_penalty=1.2`: hệ số phạt lặp giúp **Seq2seq** cải thiện rõ rệt (**+1.04 đến +1.47 BLEU**, giảm lỗi lặp cụm từ ở RNN), nhưng trên **Transformer** lại phạt nhẹ một số hư từ tiếng Việt cần thiết (**26.71 → 26.36**, `-0.35 BLEU`).

### 2. Nghiên cứu Cắt bỏ thành phần — Transformer Ablation Study (BPE 16k, Beam `k=4, alpha=0.6, rep=1.0`)

| Biến thể Transformer | Cấu hình | Số tham số | Best Ep | Val PPL | Thời gian / Epoch (T4) | Test BLEU | Chênh lệch ($\Delta$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Base (Chuẩn)** | `N=4, H=8, PE=True, LS=0.1` | 19.68M | 13 | 12.01 | 165.8s | **26.71** | — |
| Giảm số lớp (`L2H8`) | `N=2, H=8` | 15.99M | 10 | 12.55 | 106.2s | 26.10 | -0.61 |
| Giảm số head (`L4H4`) | `N=4, H=4` (`d_k=64`) | 19.68M | 15 | 12.06 | 144.7s | **27.06** | **+0.35** |
| Bỏ Positional Encoding | `use_pe=False` | 19.68M | 9 | 20.29 | 156.3s | 14.07 | **-12.64** |
| Bỏ Label Smoothing | `smoothing=0.0` | 19.68M | 11 | 12.03 | 144.0s | 26.20 | -0.51 |

### 3. So sánh 3 bộ Tokenizer trên `tst2013` (1,268 câu)

| Tokenizer | Vocab (En / Vi) | Tỉ lệ `<unk>` En / Vi | Độ dài TB En / Vi (tokens) | Seq2seq BLEU (`rep=1.0` / `1.2`) | Transformer BLEU (`rep=1.0`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Word-level | `25,000 / 11,838` | `2.02% / 0.67%` | `21.08 / 26.56` | `11.47 / 12.94` | `24.47` |
| BPE (HuggingFace) | `16,000 / 16,000` | `0.00% / 0.00%` | `22.90 / 26.93` | **`12.44 / 13.48`** | `26.71` |
| SentencePiece (Unigram) | `16,000 / 13,051` | `0.20% / 0.19%` | `27.03 / 29.09` | `11.27 / 12.56` | **`26.85`** |

### 4. Phân tích theo Độ dài câu nguồn (`tst2013`) & Benchmark Giải mã

| Mô hình | Câu ngắn `<15` (485 câu) | Câu trung bình `15–30` (530 câu) | Câu dài `>30` (253 câu) | Overall BLEU | Greedy BLEU (ms/câu) | Beam `k=5, α=0.6` (ms/câu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Seq2seq BiLSTM + Luong (BPE, `rep=1.2`) | 17.26 | 14.13 | 11.37 | 13.48 | 11.29 (`37.0 ms`) | 13.45 (`215.0 ms`) |
| Transformer Base (BPE, `rep=1.2`) | 28.68 | 27.09 | 24.62 | 26.36 | 25.37 (`174.8 ms`) | 26.31 (`889.4 ms`) |
| *VietAI/envit5-translation (Beam `k=4`)* | *35.78* | *38.23* | *39.07* | *38.39* | *—* | *—* |

---

## 🔗 TÀI NGUYÊN, CHECKPOINTS & LOGS

Do giới hạn dung lượng GitHub, toàn bộ 11 checkpoints `.pt`, bộ Tokenizer BPE/SPM, dữ liệu đã xử lý, file kết quả thực nghiệm và bộ ảnh Attention Heatmap (300 DPI) được lưu trữ tập trung tại Google Drive và Weights & Biases:

* 📥 **Google Drive (Checkpoints, Results, Heatmaps & Data):** [BTL_DL_Translation on Google Drive](https://drive.google.com/drive/folders/1PutVONdSCHuxoUoySkQm7-xl91OCGNEs)
* 📊 **Weights & Biases Project Dashboard:** [btl-dl-translation-iwslt15 on W&B](https://wandb.ai/luuson-vnu-university-of-engineering-and-technology/btl-dl-translation-iwslt15)
