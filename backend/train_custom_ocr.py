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
from torchvision import transforms

"""
Fine-tunes Microsoft TrOCR on the RxHandBD-ML clinical prescription dataset.
Modified to use TrOCR-LARGE and Data Augmentation for "increased" model power.
"""

# ── Dataset class with Data Augmentation ───────────────────────────────────────

class MedicalPrescriptionDataset(Dataset):
    def __init__(self, root_dir: str, df: pd.DataFrame,
                 processor: TrOCRProcessor, max_target_length: int = 128, train=True):
        self.root_dir = root_dir
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length
        self.train = train
        
        # Robust augmentation pipeline
        self.augment = transforms.Compose([
            transforms.RandomRotation(degrees=5),
            transforms.ColorJitter(brightness=0.3, contrast=0.3),
            transforms.GaussianBlur(kernel_size=(3, 3), sigma=(0.1, 0.5)),
            transforms.RandomPerspective(distortion_scale=0.1, p=0.5),
        ]) if train else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        file_col = "file_name" if "file_name" in self.df.columns else "Images"
        text_col = "text"      if "text"      in self.df.columns else "Text"

        file_name = row[file_col]
        text      = str(row[text_col])

        img_path = os.path.join(self.root_dir, file_name)
        image = Image.open(img_path).convert("RGB")
        
        if self.augment:
            image = self.augment(image)

        pixel_values = self.processor(image, return_tensors="pt").pixel_values

        encoding = self.processor.tokenizer(
            text, padding="max_length", max_length=self.max_target_length, truncation=True,
        )
        labels = [tok if tok != self.processor.tokenizer.pad_token_id else -100 for tok in encoding.input_ids]

        return {
            "pixel_values": pixel_values.squeeze(),
            "labels": torch.tensor(labels),
        }

# ── Metrics ───────────────────────────────────────────────────────────────────

def cer(reference: str, hypothesis: str) -> float:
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
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        pred_str  = processor.batch_decode(pred_ids,  skip_special_tokens=True)
        label_str = processor.batch_decode(label_ids, skip_special_tokens=True)
        avg_cer = np.mean([cer(ref, hyp) for ref, hyp in zip(label_str, pred_str)])
        return {"cer": round(float(avg_cer), 4)}
    return compute_metrics

# ── Training ──────────────────────────────────────────────────────────────────

def train_model(dataset_dir: str, labels_csv_path: str,
                output_dir: str = "./custom_medical_ocr_model",
                num_epochs: int = 10,
                batch_size: int = 2):
    print("Loading UPGRADED TrOCR-LARGE Model...")
    model_name = "microsoft/trocr-large-handwritten"
    processor = TrOCRProcessor.from_pretrained(model_name)
    model     = VisionEncoderDecoderModel.from_pretrained(model_name)

    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id           = processor.tokenizer.pad_token_id
    model.config.vocab_size             = model.config.decoder.vocab_size
    model.config.num_beams = 4
    model.config.early_stopping = True

    df = pd.read_csv(labels_csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "images" in df.columns and "file_name" not in df.columns:
        df.rename(columns={"images": "file_name"}, inplace=True)

    df = df[df["text"].notna() & (df["text"].str.upper() != "UNREADABLE")]
    train_df = df.sample(frac=0.8, random_state=42)
    val_df   = df.drop(train_df.index)

    train_dataset = MedicalPrescriptionDataset(dataset_dir, train_df, processor, train=True)
    eval_dataset  = MedicalPrescriptionDataset(dataset_dir, val_df,   processor, train=False)

    use_gpu = torch.cuda.is_available()
    training_args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        predict_with_generate=True,
        eval_strategy="steps",
        save_strategy="steps",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        fp16=use_gpu,
        num_train_epochs=num_epochs,
        logging_steps=20,
        save_steps=200,
        eval_steps=200,
        load_best_model_at_end=True,
        metric_for_best_model="cer",
        greater_is_better=False,
        report_to="none",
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

    print(f"Starting fine-tuning for {num_epochs} epochs with Data Augmentation...")
    trainer.train()
    processor.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print("Done! High-power model saved.")

if __name__ == "__main__":
    DATASET_DIR    = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\RxHandBD-ML\Train_Set"
    LABELS_CSV     = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\RxHandBD-ML\Train_Label.csv"
    OUTPUT_DIR     = r"c:\PROGRAMING PROBLEMS\AI-ML\medical pricription\backend\custom_medical_ocr_model"

    if os.path.exists(DATASET_DIR) and os.path.exists(LABELS_CSV):
        train_model(DATASET_DIR, LABELS_CSV, OUTPUT_DIR)
    else:
        print("ERROR: Paths not found.")
