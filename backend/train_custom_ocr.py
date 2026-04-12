import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    default_data_collator,
    EarlyStoppingCallback,
)
import numpy as np

"""
Fine-tunes Microsoft TrOCR on the RxHandBD-ML clinical prescription dataset.

Expected CSV columns:
  file_name   – image filename relative to dataset_dir
  text        – ground-truth transcription for that image

Run via:
  cd backend
  python train_custom_ocr.py
"""

# ── Dataset class ──────────────────────────────────────────────────────────────

class MedicalPrescriptionDataset(Dataset):
    def __init__(self, root_dir: str, df: pd.DataFrame,
                 processor: TrOCRProcessor, max_target_length: int = 128):
        self.root_dir = root_dir
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        # ── Normalise column names (handles both 'file_name'/'Images' & 'text'/'Text') ──
        row = self.df.iloc[idx]
        file_col = "file_name" if "file_name" in self.df.columns else "Images"
        text_col = "text"      if "text"      in self.df.columns else "Text"

        file_name = row[file_col]
        text      = str(row[text_col])

        # Load image
        img_path = os.path.join(self.root_dir, file_name)
        image = Image.open(img_path).convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt").pixel_values

        # Tokenise labels — replace padding tokens with -100 (ignored in loss)
        encoding = self.processor.tokenizer(
            text,
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
        )
        labels = [
            tok if tok != self.processor.tokenizer.pad_token_id else -100
            for tok in encoding.input_ids
        ]

        return {
            "pixel_values": pixel_values.squeeze(),
            "labels": torch.tensor(labels),
        }


# ── CER metric ────────────────────────────────────────────────────────────────

def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (lower = better)."""
    r, h = list(reference), list(hypothesis)
    d = np.zeros((len(r) + 1, len(h) + 1), dtype=int)
    for i in range(len(r) + 1): d[i][0] = i
    for j in range(len(h) + 1): d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + cost)
    return d[len(r)][len(h)] / max(len(r), 1)

def compute_metrics_factory(processor):
    def compute_metrics(pred):
        label_ids = pred.label_ids
        pred_ids  = pred.predictions

        # Decode — replace -100 (padding mask) back to pad token ID
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)

        avg_cer = np.mean([cer(ref, hyp) for ref, hyp in zip(label_str, pred_str)])
        return {"cer": round(float(avg_cer), 4)}
    return compute_metrics


# ── Training function ─────────────────────────────────────────────────────────

def train_model(dataset_dir: str, labels_csv_path: str,
                output_dir: str = "./custom_medical_ocr_model",
                num_epochs: int = 5,
                batch_size: int = 4):
    """
    Fine-tune TrOCR on the custom prescription dataset.

    Args:
        dataset_dir:      Folder containing the prescription images.
        labels_csv_path:  CSV with columns 'file_name' and 'text'.
        output_dir:       Where to save checkpoints and the final model.
        num_epochs:       Number of training epochs (default 5; increase for small datasets).
        batch_size:       Per-device batch size (reduce to 2 if VRAM is limited).
    """
    print("Loading Base TrOCR Model (Handwritten)...")
    processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
    model     = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

    # Required config for seq2seq generation
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size
    # Beam search improves prescription word accuracy over greedy
    model.config.num_beams = 4
    model.config.early_stopping = True

    print(f"Loading labels from: {labels_csv_path}")
    df = pd.read_csv(labels_csv_path)

    # Normalise column names to lowercase
    df.columns = [c.strip().lower() for c in df.columns]
    if "images" in df.columns and "file_name" not in df.columns:
        df.rename(columns={"images": "file_name"}, inplace=True)

    # Remove rows with missing or UNREADABLE pseudo-labels
    df = df[df["text"].notna() & (df["text"].str.upper() != "UNREADABLE") & (df["text"].str.upper() != "ERROR")]
    print(f"Usable samples after cleaning: {len(df)}")

    # 80/20 train-validation split
    train_df = df.sample(frac=0.8, random_state=42)
    val_df   = df.drop(train_df.index)

    train_dataset = MedicalPrescriptionDataset(dataset_dir, train_df, processor)
    eval_dataset  = MedicalPrescriptionDataset(dataset_dir, val_df,   processor)
    print(f"Train samples: {len(train_dataset)}  |  Validation samples: {len(eval_dataset)}")

    use_gpu = torch.cuda.is_available()
    print(f"GPU acceleration: {'ON (' + torch.cuda.get_device_name(0) + ')' if use_gpu else 'OFF (CPU)'}")

    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=True,
        eval_strategy="steps",
        save_strategy="steps",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        fp16=use_gpu,                      # AMP speeds up GPU training significantly
        num_train_epochs=num_epochs,
        logging_steps=25,
        save_steps=500,
        eval_steps=500,
        load_best_model_at_end=True,       # required for EarlyStoppingCallback
        metric_for_best_model="cer",
        greater_is_better=False,           # lower CER is better
        report_to="none",                  # disable wandb / remote logging
    )

    trainer = Seq2SeqTrainer(
        model=model,
        processing_class=processor.tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
        compute_metrics=compute_metrics_factory(processor),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Saving final model to: {output_dir}")
    processor.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print("Done! Model saved successfully.")


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== TrOCR Medical Prescription Fine-Tuning ===")

    DATASET_DIR    = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\RxHandBD-ML\Train_Set"
    LABELS_CSV     = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\RxHandBD-ML\Train_Label.csv"
    OUTPUT_DIR     = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\backend\custom_medical_ocr_model"

    if os.path.exists(DATASET_DIR) and os.path.exists(LABELS_CSV):
        train_model(
            dataset_dir=DATASET_DIR,
            labels_csv_path=LABELS_CSV,
            output_dir=OUTPUT_DIR,
            num_epochs=5,
            batch_size=4,
        )
    else:
        print(f"ERROR: Dataset or labels CSV not found.")
        print(f"  Dataset dir : {DATASET_DIR}")
        print(f"  Labels CSV  : {LABELS_CSV}")
