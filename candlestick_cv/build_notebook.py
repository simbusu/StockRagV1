import json

with open("labeling/swing_structure.py") as f:
    SWING_STRUCTURE_SRC = f.read()

with open("rendering/chart_renderer.py") as f:
    CHART_RENDERER_SRC = f.read()


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


cells = []

cells.append(md("""# Candlestick Pattern Classifier — BOS / CHoCH Market Structure (Computer Vision)

AIMLCZG546 — Assignment 2, Group 114, Sub-task 5 (Computer Vision).

Fine-tunes a ViT (or ResNet-18 fallback) to classify candlestick chart
crops into the market-structure taxonomy from the Problem Statement §9:
`BOS_BULLISH`, `BOS_BEARISH`, `CHOCH_BULLISH`, `CHOCH_BEARISH`, `NONE`.

**Labels are generated programmatically, not by hand**, right in this
notebook (Sections 1-4 below) — a rule-based swing-point/BOS/CHoCH
detector (same "rule-based label generation from raw OHLC" pattern as
the companion Nifty 50 dashboard project's `compute_candlestick_patterns`) runs over real Yahoo
Finance OHLC history, then a 30-bar candlestick chart crop is rendered
ending on each labeled bar. No external script or manual upload needed —
run this notebook top to bottom and it produces its own training data.

**Run this in Colab with a GPU runtime.** Sibling notebook to
`RAG_Nifty50_Prototypev2_executed.ipynb` and
`FinBERT_Finetune_FinancialPhraseBank.ipynb` — same "build in Colab, wire
into the FastAPI service after" pattern.
"""))

cells.append(md("## 1. Setup — mount Drive, install dependencies"))
cells.append(code("""from google.colab import drive
drive.mount('/content/drive')

import os
DRIVE_ROOT = "/content/drive/MyDrive/candlestick_pattern_finetune"
DATASET_DIR = f"{DRIVE_ROOT}/dataset"
IMAGES_DIR = f"{DATASET_DIR}/images"
os.makedirs(IMAGES_DIR, exist_ok=True)
print(f"Dataset will be written to: {DATASET_DIR}")
"""))
cells.append(
    code(
        """!pip install -q mplfinance yfinance transformers datasets accelerate scikit-learn evaluate torchvision
print("Python packages installed.")
"""
    )
)

cells.append(md("""## 2. Swing-point / BOS / CHoCH label generator

Inlined directly from `candlestick_cv/labeling/swing_structure.py` (see
that file for the fuller design commentary) so this notebook has no
external file dependency. Implements the taxonomy from the Problem
Statement §9: swing highs/lows classified as HH/HL/LH/LL, and
Break-of-Structure / Change-of-Character events detected from body-close
breaks relative to the prevailing trend.
"""))
cells.append(code(SWING_STRUCTURE_SRC))

cells.append(md("""## 3. Chart renderer

Inlined from `candlestick_cv/rendering/chart_renderer.py`. Renders a
30-bar candlestick crop (224×224, matching ViT/ResNet input size) ending
on a given bar — this is what the classifier actually sees.
"""))
cells.append(code(CHART_RENDERER_SRC))

cells.append(md("""## 4. Fetch real OHLC data and build the labeled image dataset

Pulls ~2 years of daily history per ticker from Yahoo Finance via
`yfinance`, labels it with the detector above, and renders one chart crop
per structure event (BOS/CHoCH) plus a capped random sample of `NONE`
bars — the same balancing approach as
`generate_training_dataset.py`.

Edit `TICKERS` to the Nifty 50 list from the companion Nifty 50 dashboard project's `config.py` for a
real training run — the default list below is a small subset just to
keep a first run fast.
"""))
cells.append(code("""import csv
import numpy as np
import pandas as pd
import yfinance as yf

TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "KOTAKBANK.NS",
    # add the remaining Nifty 50 tickers from the companion Nifty 50 dashboard project's config.py for a full run
]
MAX_NONE_PER_TICKER = 20  # cap so the dataset isn't overwhelmingly NONE-labeled


def fetch_real_ohlc(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period)
    return df[["Open", "High", "Low", "Close"]].dropna()


def build_dataset_for_ticker(ticker: str, df: pd.DataFrame, writer) -> int:
    labeled = label_dataframe(df.reset_index(drop=True))
    labeled.index = df.index  # keep DatetimeIndex for mplfinance

    event_rows = labeled[labeled["structure_event"] != "NONE"]
    none_rows = labeled[labeled["structure_event"] == "NONE"].sample(
        n=min(MAX_NONE_PER_TICKER, len(labeled)), random_state=0
    )

    n_written = 0
    for idx, row in pd.concat([event_rows, none_rows]).sort_index().iterrows():
        pos = labeled.index.get_loc(idx)
        if pos < WINDOW_SIZE - 1:
            continue
        label = row["structure_event"]
        fname = f"{ticker.replace('.', '_')}_{pos}_{label}.png"
        save_window_png(df, pos, f"{IMAGES_DIR}/{fname}")
        writer.writerow([fname, ticker, pos, label])
        n_written += 1
    return n_written


labels_path = f"{DATASET_DIR}/labels.csv"
total = 0
with open(labels_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "ticker", "bar_index", "label"])
    for ticker in TICKERS:
        try:
            df = fetch_real_ohlc(ticker)
            n = build_dataset_for_ticker(ticker, df, writer)
            print(f"[{ticker}] wrote {n} labeled chart images")
            total += n
        except Exception as e:
            print(f"[{ticker}] SKIPPED — fetch/label/render failed: {e}")

print(f"\\nDone. {total} images written to {IMAGES_DIR}")
print(f"Labels file: {labels_path}")
"""))

cells.append(md("## 5. Load labels.csv and build train/test splits"))
cells.append(code("""import pandas as pd
from sklearn.model_selection import train_test_split

labels_df = pd.read_csv(f"{DATASET_DIR}/labels.csv")
print(labels_df.shape)
print(labels_df['label'].value_counts())

LABELS = sorted(labels_df['label'].unique().tolist())
label2id = {l: i for i, l in enumerate(LABELS)}
id2label = {i: l for l, i in label2id.items()}
print("Classes:", LABELS)

# CHoCH events are rare by construction (genuine trend reversals are
# infrequent) — stratify to keep every class represented in both splits,
# and fall back to a non-stratified split with a warning if any class has
# too few examples to stratify at all.
try:
    train_df, test_df = train_test_split(
        labels_df, test_size=0.2, random_state=42, stratify=labels_df['label']
    )
except ValueError as e:
    print(f"Stratified split failed ({e}) — falling back to a plain random split. "
          f"Consider generating more data (more tickers / longer history) to fix this properly.")
    train_df, test_df = train_test_split(labels_df, test_size=0.2, random_state=42)

print(f"Train: {len(train_df)} | Test: {len(test_df)}")
"""))

cells.append(md("""## 6. Class weighting

Because BOS events vastly outnumber CHoCH events (true reversals are rare
in any market), training on plain cross-entropy would let the model
mostly ignore CHoCH and still score well on accuracy. Inverse-frequency
class weights fed into the loss fix this — the metric to actually judge
convergence by is macro-F1 (unweighted across classes), not raw accuracy.
"""))
cells.append(code("""import numpy as np
import torch

class_counts = train_df['label'].value_counts().reindex(LABELS).fillna(0).values
class_weights = (class_counts.sum() / (len(LABELS) * np.maximum(class_counts, 1)))
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
print(dict(zip(LABELS, class_weights.round(2))))
"""))

cells.append(md("""## 7. Dataset + processor

Uses `google/vit-base-patch16-224` as the base checkpoint — swap
`BASE_MODEL` for a ResNet-18 (`microsoft/resnet-18`) if you want a
lighter/faster-to-train fallback; the rest of this notebook is written to
work with either via `AutoImageProcessor` / `AutoModelForImageClassification`.
"""))
cells.append(code("""from PIL import Image
from torch.utils.data import Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

BASE_MODEL = "google/vit-base-patch16-224"   # or "microsoft/resnet-18" for a lighter model
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

processor = AutoImageProcessor.from_pretrained(BASE_MODEL)

class CandlestickPatternDataset(Dataset):
    def __init__(self, df, image_dir, processor):
        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.processor = processor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image = Image.open(f"{self.image_dir}/{row['filename']}").convert("RGB")
        pixel_values = self.processor(image, return_tensors="pt")["pixel_values"][0]
        return {"pixel_values": pixel_values, "labels": label2id[row["label"]]}

train_dataset = CandlestickPatternDataset(train_df, f"{DATASET_DIR}/images", processor)
test_dataset = CandlestickPatternDataset(test_df, f"{DATASET_DIR}/images", processor)
print(f"Train dataset: {len(train_dataset)} | Test dataset: {len(test_dataset)}")
"""))

cells.append(md("## 8. Load the model (random-init classification head — this is the fine-tuning step)"))
cells.append(code("""model = AutoModelForImageClassification.from_pretrained(
    BASE_MODEL,
    num_labels=len(LABELS),
    id2label=id2label,
    label2id=label2id,
    ignore_mismatched_sizes=True,
).to(device)
print(f"Loaded {BASE_MODEL} with a fresh {len(LABELS)}-class classification head.")
"""))

cells.append(md("""## 9. "Before" — untrained classification head, on the test split

The backbone is pretrained (ImageNet), but the classification head is
randomly initialized, so this baseline is close to chance level — the
correct comparison point for "how much did fine-tuning help".
"""))
cells.append(code("""import time
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

def evaluate_model(model, dataset, batch_size=16, label_name="run"):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    all_preds, all_labels = [], []

    start = time.perf_counter()
    n_examples = 0
    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"]
            outputs = model(pixel_values=pixel_values)
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
            n_examples += len(labels)
    elapsed = time.perf_counter() - start

    acc = accuracy_score(all_labels, all_preds)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(LABELS))))
    throughput = n_examples / elapsed
    latency_ms = (elapsed / n_examples) * 1000

    print(f"\\n=== {label_name} ===")
    print(f"Accuracy:   {acc:.4f}")
    print(f"F1 (macro): {f1_macro:.4f}")
    print(f"Throughput: {throughput:.1f} images/sec | Latency: {latency_ms:.2f} ms/image")
    print("Confusion matrix, label order:", LABELS)
    print(cm)
    print(classification_report(all_labels, all_preds, target_names=LABELS, zero_division=0))
    return {"label": label_name, "accuracy": acc, "f1_macro": f1_macro,
            "throughput_images_per_sec": throughput, "latency_ms_per_image": latency_ms,
            "confusion_matrix": cm.tolist()}

before_metrics = evaluate_model(model, test_dataset, label_name="BEFORE fine-tuning (random head)")
"""))

cells.append(md("## 10. Fine-tune with class-weighted loss"))
cells.append(code("""from transformers import TrainingArguments, Trainer
import torch.nn as nn

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro", zero_division=0),
    }

training_args = TrainingArguments(
    output_dir=f"{DRIVE_ROOT}/checkpoints",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=8,
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_steps=10,
    report_to="none",
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

train_result = trainer.train()
print(train_result)
"""))

cells.append(md('## 11. "After" — same test split, same evaluate_model() function'))
cells.append(code("""after_metrics = evaluate_model(model, test_dataset, label_name="AFTER fine-tuning")

print("\\n=== Before vs After ===")
print(f"Accuracy:   {before_metrics['accuracy']:.4f}  ->  {after_metrics['accuracy']:.4f}"
      f"  ({(after_metrics['accuracy'] - before_metrics['accuracy'])*100:+.1f} pts)")
print(f"F1 (macro): {before_metrics['f1_macro']:.4f}  ->  {after_metrics['f1_macro']:.4f}"
      f"  ({(after_metrics['f1_macro'] - before_metrics['f1_macro'])*100:+.1f} pts)")
"""))

cells.append(md("""## 12. Save the fine-tuned model

Saved in standard Hugging Face format so `app/routers/pattern.py` can load
it with `AutoModelForImageClassification.from_pretrained(<this path>)` —
same auto-detect pattern as `/sentiment` and `/chat`.
"""))
cells.append(code("""SAVE_PATH = f"{DRIVE_ROOT}/model"
trainer.save_model(SAVE_PATH)
processor.save_pretrained(SAVE_PATH)
print(f"Fine-tuned model saved to: {SAVE_PATH}")

import json
with open(f"{DRIVE_ROOT}/before_after_metrics.json", "w") as f:
    json.dump({"before": before_metrics, "after": after_metrics}, f, indent=2)
print("Before/after metrics saved alongside the model for the report.")
"""))

cells.append(md("""## 13. Next step — wire into the FastAPI service

```bash
export PATTERN_MODEL_PATH=/path/to/candlestick_pattern_finetune/model
```

`app/routers/pattern.py` auto-detects this env var and loads the real
model, falling back to the uniform-probability stub if it's unset or
unloadable — mirrors `/sentiment`'s `FINBERT_MODEL_PATH` pattern exactly.

**Important caveat, restated from the Problem Statement §9.3:** this
classifier recognises and labels BOS/CHoCH structural patterns from chart
images — it is a computer-vision recognition task, not a claim that these
patterns predict future price movement. Keep this separate from
the companion Nifty 50 dashboard project's statistically validated Random Forest / XGBoost Buy/Sell
signal in the report and demo.
"""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
        "accelerator": "GPU",
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

with open("/home/claude/stock_nlp_service/candlestick_cv/Candlestick_Pattern_ViT_Finetune.ipynb", "w") as f:
    json.dump(nb, f, indent=1)

print("Notebook written.")
