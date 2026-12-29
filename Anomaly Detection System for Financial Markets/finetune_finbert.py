"""
finetune_finbert.py — Fine-tuning FinBERT on energy market sentiment data.

Run: python finetune_finbert.py
Output: models/finbert_energy/ (saved model)
"""

import json
import os
import logging
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW

from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────
MODEL_NAME   = "ProsusAI/finbert"
OUTPUT_DIR   = os.path.join("models", "finbert_energy")
MAX_LENGTH   = 128
BATCH_SIZE   = 8
EPOCHS       = 8
LEARNING_RATE = 2e-5
RANDOM_SEED  = 42

LABEL2ID = {"positive": 0, "negative": 1, "neutral": 2}
ID2LABEL = {0: "positive", 1: "negative", 2: "neutral"}

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Dataset ───────────────────────────────────────────────────

# Training data — energy market events
TRAINING_DATA = [
  {
    "date": "2020-03-09",
    "text": "Oil prices plunge 30 percent as Saudi Arabia launches price war against Russia amid pandemic demand slump.",
    "label": "negative"
  },
  {
    "date": "2020-03-18",
    "text": "Global crude prices slide to multi-year lows as spreading coronavirus lockdowns paralyze transport and fuel demand.",
    "label": "negative"
  },
  {
    "date": "2020-04-20",
    "text": "US WTI crude futures settle below zero for the first time in history as storage capacity nears limit.",
    "label": "negative"
  },
  {
    "date": "2020-04-21",
    "text": "Historic energy market rout continues with global oil benchmarks falling sharply alongside negative US futures.",
    "label": "negative"
  },
  {
    "date": "2020-05-01",
    "text": "OPEC and its allies implement a record 9.7 million barrels per day production cut to counter demand destruction.",
    "label": "positive"
  },
  {
    "date": "2020-05-18",
    "text": "Oil prices rise to two-month highs as European lockdowns ease and fuel demand begins initial recovery.",
    "label": "positive"
  },
  {
    "date": "2020-09-08",
    "text": "Brent crude falls below 40 dollars per barrel after OPEC downgrades its global oil demand forecast.",
    "label": "negative"
  },
  {
    "date": "2021-01-05",
    "text": "Oil prices climb as Saudi Arabia pledges additional voluntary output cuts at the latest OPEC+ meeting.",
    "label": "positive"
  },
  {
    "date": "2021-03-18",
    "text": "Crude prices drop for a fifth day following an increase in US inventories and European vaccine rollouts halting.",
    "label": "negative"
  },
  {
    "date": "2021-03-23",
    "text": "A massive container ship blocks the Suez Canal, disrupting global maritime transit and vital energy shipping lanes.",
    "label": "negative"
  },
  {
    "date": "2021-07-05",
    "text": "OPEC+ ministers agree to gradually increase oil supply from August to meet recovering global demand.",
    "label": "positive"
  },
  {
    "date": "2021-07-19",
    "text": "Oil prices tumble nearly 7 percent as rapid spread of the Delta variant fuels global demand growth concerns.",
    "label": "negative"
  },
  {
    "date": "2021-11-26",
    "text": "Global oil prices crash over 10 percent as discovery of the Omicron variant triggers widespread market selloff.",
    "label": "negative"
  },
  {
    "date": "2022-01-17",
    "text": "Rising geopolitical tensions between Russia and Ukraine add energy supply risk premium to crude prices.",
    "label": "positive"
  },
  {
    "date": "2022-02-21",
    "text": "Oil benchmarks advance as Russia recognizes breakaway regions in eastern Ukraine, escalating supply disruptions.",
    "label": "positive"
  },
  {
    "date": "2022-02-24",
    "text": "Brent crude surges past 100 dollars per barrel as Russia launches a full-scale military invasion of Ukraine.",
    "label": "positive"
  },
  {
    "date": "2022-03-01",
    "text": "Oil jumps above 105 dollars as sanctions intensify and traders avoid purchasing Russian crude supplies.",
    "label": "positive"
  },
  {
    "date": "2022-03-07",
    "text": "Brent spikes to 130 dollars per barrel as the United States and European allies consider an embargo on Russian oil.",
    "label": "positive"
  },
  {
    "date": "2022-03-09",
    "text": "Oil prices suffer sharpest one-day decline in two years on reports of potential diplomatic progress in Ukraine.",
    "label": "negative"
  },
  {
    "date": "2022-04-05",
    "text": "Western nations prepare new sanctions against Russia over civilian deaths in Bucha, keeping energy markets volatile.",
    "label": "negative"
  },
  {
    "date": "2022-06-01",
    "text": "European Union leaders reach an agreement to ban the majority of Russian oil imports by the end of the year.",
    "label": "negative"
  },
  {
    "date": "2022-08-01",
    "text": "Crude futures fall as weakening global factory data and a strong US dollar pressure the demand outlook.",
    "label": "negative"
  },
  {
    "date": "2022-09-26",
    "text": "European natural gas prices jump following major pressure drops and suspected sabotage on the Nord Stream pipelines.",
    "label": "negative"
  },
  {
    "date": "2022-10-05",
    "text": "OPEC+ agrees to a 2 million barrels per day output cut, representing its largest reduction since 2020.",
    "label": "positive"
  },
  {
    "date": "2022-11-23",
    "text": "Oil prices slide as G7 nations consider a higher-than-expected price cap on Russian crude at 60 dollars.",
    "label": "negative"
  },
  {
    "date": "2023-04-03",
    "text": "Crude prices surge after Saudi Arabia and other OPEC+ producers announce surprise voluntary output cuts.",
    "label": "positive"
  },
  {
    "date": "2023-07-31",
    "text": "Oil posts its biggest monthly gain in over a year as Saudi Arabia extends its unilateral supply cut.",
    "label": "positive"
  },
  {
    "date": "2023-10-04",
    "text": "Global energy markets monitor Middle East tensions following a surprise offensive by Hamas inside Israel.",
    "label": "negative"
  },
  {
    "date": "2023-10-07",
    "text": "Traders assess potential shipping risks in the Strait of Hormuz as full-scale war breaks out between Israel and Gaza.",
    "label": "negative"
  },
  {
    "date": "2023-12-26",
    "text": "Major maritime shippers divert vessels away from the Red Sea as Houthi militant attacks on commercial ships escalate.",
    "label": "negative"
  },
  {
    "date": "2024-01-12",
    "text": "US and British air strikes against Houthi military targets in Yemen trigger a jump in regional energy risk premiums.",
    "label": "negative"
  },
  {
    "date": "2024-04-14",
    "text": "Global energy markets brace for volatility after Iran launches direct drone and missile strikes against Israel.",
    "label": "negative"
  },
  {
    "date": "2024-06-02",
    "text": "OPEC+ extends its deep production cuts into 2025 to support prices amid slower global demand growth.",
    "label": "positive"
  },
  {
    "date": "2024-09-05",
    "text": "Brent crude hits multi-month lows as concerns over weak manufacturing and economic data from China intensify.",
    "label": "negative"
  },
  {
    "date": "2025-01-20",
    "text": "President Trump assumes office and pledges to lift domestic energy restrictions to maximize US oil output.",
    "label": "negative"
  },
  {
    "date": "2025-04-03",
    "text": "Oil prices decline following a significant OPEC+ production increase alongside new US tariff announcements.",
    "label": "negative"
  },
  {
    "date": "2025-04-09",
    "text": "Energy markets stabilize and stock indices rally after the US administration announces a 90-day pause on new tariffs.",
    "label": "positive"
  },
  # ── Extra examples for balance ────────────────────────────
  {
    "date": "extra_01",
    "text": "Crude oil inventories decline sharply, tightening global supply and pushing prices to monthly highs.",
    "label": "positive"
  },
  {
    "date": "extra_02",
    "text": "Refinery outages reduce gasoline supply, sending fuel prices higher across US markets.",
    "label": "positive"
  },
  {
    "date": "extra_03",
    "text": "Cold winter weather boosts natural gas and heating oil demand, lifting energy complex.",
    "label": "positive"
  },
  {
    "date": "extra_04",
    "text": "Oil demand outlook cut again as global recession fears deepen and manufacturing slows.",
    "label": "negative"
  },
  {
    "date": "extra_05",
    "text": "Gasoline prices fall at the pump as crude oil drops and refinery output increases.",
    "label": "negative"
  },
  {
    "date": "extra_06",
    "text": "Natural gas futures plunge on warmer-than-expected weather forecast reducing heating demand.",
    "label": "negative"
  },
  {
    "date": "extra_07",
    "text": "Oil prices little changed as investors await key US inflation data and Fed meeting outcome.",
    "label": "neutral"
  },
  {
    "date": "extra_08",
    "text": "Energy markets steady ahead of OPEC+ ministerial meeting expected to maintain current output levels.",
    "label": "neutral"
  },
  {
    "date": "2020-03-09",
    "text": "Natural gas futures decline as coronavirus demand destruction ripples through energy markets.",
    "label": "negative"
  },
  {
    "date": "2020-04-01",
    "text": "US natural gas inventories build rapidly as industrial demand collapses due to economic lockdowns.",
    "label": "negative"
  },
  {
    "date": "2020-10-01",
    "text": "Natural gas prices advance on long-range forecasts pointing to unseasonably cold winter weather.",
    "label": "positive"
  },
  {
    "date": "2021-01-10",
    "text": "A severe polar vortex drives spot natural gas prices and heating demand to multi-year highs.",
    "label": "positive"
  },
  {
    "date": "2021-08-01",
    "text": "Natural gas futures climb as Hurricane Ida forces widespread production shutdowns along the Gulf Coast.",
    "label": "positive"
  },
  {
    "date": "2021-10-01",
    "text": "European wholesale gas benchmarks surge to historic records as tight supplies trigger a continental energy crisis.",
    "label": "positive"
  },
  {
    "date": "2021-12-01",
    "text": "Natural gas prices spike in Europe as Russia reduces supply volumes traveling through Ukrainian transit pipelines.",
    "label": "positive"
  },
  {
    "date": "2022-01-27",
    "text": "European natural gas markets trade higher as regional storage inventories drop to historic seasonal lows.",
    "label": "positive"
  },
  {
    "date": "2022-06-15",
    "text": "US natural gas prices tumble following an explosion and fire at the Freeport LNG export facility.",
    "label": "negative"
  },
  {
    "date": "2022-08-22",
    "text": "European natural gas jumps to a record 340 euros per megawatt-hour on deepening pipeline supply fears.",
    "label": "positive"
  },
  {
    "date": "2022-10-01",
    "text": "European gas futures ease as regional storage sites fill to 90 percent capacity ahead of winter schedule.",
    "label": "negative"
  },
  {
    "date": "2022-12-01",
    "text": "Natural gas prices decline as unseasonably warm winter weather forecasts damp regional heating demand.",
    "label": "negative"
  },
  {
    "date": "2023-01-01",
    "text": "European natural gas sinks to pre-war levels as mild winter weather mitigates severe supply crisis risks.",
    "label": "negative"
  },
  {
    "date": "2023-06-01",
    "text": "US natural gas prices hit three-year lows as domestic production outpaces seasonal storage capacity requirements.",
    "label": "negative"
  },
  {
    "date": "2023-09-01",
    "text": "Global gas benchmarks move higher as strike action at Australian LNG plants threatens international supplies.",
    "label": "positive"
  },
  {
    "date": "2024-01-01",
    "text": "Domestic natural gas futures strengthen as a nationwide cold snap increases thermal power and heating demand.",
    "label": "positive"
  },
  {
    "date": "2024-04-29",
    "text": "US natural gas falls sharply as persistent oversupply and mild spring weather pressure regional benchmarks.",
    "label": "negative"
  },
  {
    "date": "2024-09-01",
    "text": "Natural gas contracts edge lower as global market inventories approach full capacity ahead of winter heating season.",
    "label": "negative"
  },
  {
    "date": "2025-01-01",
    "text": "Natural gas futures trade higher as a winter cold wave increases domestic heating fuel consumption.",
    "label": "positive"
  },
  {
    "date": "2025-09-29",
    "text": "Wholesale natural gas prices move up unexpectedly due to an unannounced technical disruption at a major production hub.",
    "label": "positive"
  },
  {
    "date": "2020-03-15",
    "text": "National Bank of Ukraine sells dollars to support the hryvnia as global coronavirus anxiety fuels capital flight.",
    "label": "negative"
  },
  {
    "date": "2020-06-01",
    "text": "The Ukrainian hryvnia stabilizes on foreign exchange markets after the IMF approves a new standby credit facility.",
    "label": "neutral"
  },
  {
    "date": "2021-01-01",
    "text": "The Ukrainian currency remains steady against the dollar as year-end economic indicators show signs of initial stabilization.",
    "label": "neutral"
  },
  {
    "date": "2022-02-24",
    "text": "The Ukrainian hryvnia sinks and cash markets halt trading as Russia initiates a full-scale invasion of the country.",
    "label": "negative"
  },
  {
    "date": "2022-03-15",
    "text": "The National Bank of Ukraine keeps the official hryvnia exchange rate fixed at 29.25 per US dollar under martial law.",
    "label": "neutral"
  },
  {
    "date": "2022-07-24",
    "text": "Ukraine devalues the official hryvnia exchange rate by 25 percent to protect national foreign reserves.",
    "label": "negative"
  },
  {
    "date": "2022-09-01",
    "text": "The Ukrainian hryvnia gains ground on unofficial markets as agricultural export corridors bolster domestic economic resilience.",
    "label": "positive"
  },
  {
    "date": "2022-04-25",
    "text": "The National Bank of Ukraine increases borrowing costs to counter mounting wartime inflation and support currency stability.",
    "label": "neutral"
  },
  {
    "date": "2023-01-01",
    "text": "Ukraine's currency maintains a stable rate against the greenback amid steady inflows of international financial support.",
    "label": "neutral"
  },
  {
    "date": "2023-06-01",
    "text": "The Ukrainian hryvnia strengthens on local spot markets as optimism regarding long-term international reconstruction funding increases.",
    "label": "positive"
  },
  {
    "date": "2024-01-01",
    "text": "The hryvnia eases against the US dollar due to persistent defense expenditures and seasonal demand for hard currency.",
    "label": "negative"
  },
  {
    "date": "2024-04-01",
    "text": "The Ukrainian currency rallies as the arrival of western macro-financial assistance stabilizes local interbank markets.",
    "label": "positive"
  },
  {
    "date": "2024-09-01",
    "text": "The Ukrainian hryvnia depreciates as ongoing defense spending requirements outpace central bank reserves.",
    "label": "negative"
  },
  {
    "date": "2025-01-01",
    "text": "The hryvnia posts modest gains against the dollar as reports of preliminary ceasefire discussions boost domestic market confidence.",
    "label": "positive"
  },
  {
    "date": "2025-08-03",
    "text": "The National Bank of Ukraine increases foreign exchange interventions to stabilize the hryvnia against sudden corporate dollar demand.",
    "label": "neutral"
  },
]


class EnergyNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ── Training ──────────────────────────────────────────────────

def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Prepare data
    texts  = [d["text"] for d in TRAINING_DATA]
    labels = [LABEL2ID[d["label"]] for d in TRAINING_DATA]

    logger.info(f"Dataset: {len(texts)} examples")
    logger.info(f"Label distribution: { {k: labels.count(v) for k, v in LABEL2ID.items()} }")

    # Train/val split
    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels,
        test_size=0.2,
        random_state=RANDOM_SEED,
        stratify=labels,
    )
    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)}")

    # Load tokenizer and model
    logger.info(f"Loading {MODEL_NAME}...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model     = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # Datasets
    train_dataset = EnergyNewsDataset(X_train, y_train, tokenizer)
    val_dataset   = EnergyNewsDataset(X_val,   y_val,   tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=total_steps // 10,
        num_training_steps=total_steps,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")
    model.to(device)

    # Training loop
    best_val_acc = 0.0
    for epoch in range(EPOCHS):
        # ── Train ─────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            train_loss += loss.item()

        # ── Validate ──────────────────────────────────────
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch in val_loader:
                outputs = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                preds = outputs.logits.argmax(dim=-1).cpu().numpy()
                val_preds.extend(preds)
                val_true.extend(batch["labels"].numpy())

        val_acc = accuracy_score(val_true, val_preds)
        avg_loss = train_loss / len(train_loader)

        logger.info(
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.2%}"
        )

        # Save best model
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            logger.info(f"  ✅ Best model saved (acc={val_acc:.2%})")

    # Final report
    logger.info(f"\nBest validation accuracy: {best_val_acc:.2%}")
    logger.info(f"Model saved to: {OUTPUT_DIR}")

    # Classification report on val set
    model.eval()
    final_preds = []
    with torch.no_grad():
        for batch in val_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds = outputs.logits.argmax(dim=-1).cpu().numpy()
            final_preds.extend(preds)

    print("\n" + "="*50)
    print("FINE-TUNING RESULTS")
    print("="*50)
    unique_labels = sorted(set(val_true))
    label_names = [ID2LABEL[i] for i in unique_labels]
    print(classification_report(
        val_true, final_preds,
        labels=unique_labels,
        target_names=label_names,
    ))

    return OUTPUT_DIR


# ── Update finbert_sentiment.py to use fine-tuned model ──────

def update_finbert_to_use_finetuned():
    """
    After training, updates finbert_sentiment.py to load
    the fine-tuned model instead of ProsusAI/finbert.
    """
    finetuned_path = os.path.abspath(OUTPUT_DIR)
    print(f"\n✅ Fine-tuned model saved to: {finetuned_path}")
    print("\nЩоб використовувати fine-tuned модель,")
    print("в finbert_sentiment.py знайди:")
    print('    model="ProsusAI/finbert",')
    print('    tokenizer="ProsusAI/finbert",')
    print("Заміни на:")
    print(f'    model="{finetuned_path}",')
    print(f'    tokenizer="{finetuned_path}",')


if __name__ == "__main__":
    print("="*55)
    print("FinBERT Fine-Tuning — Energy Market Sentiment")
    print("="*55)
    print(f"Examples: {len(TRAINING_DATA)}")
    print(f"Labels:   positive / negative / neutral")
    print(f"Epochs:   {EPOCHS}")
    print(f"Output:   {OUTPUT_DIR}")
    print("="*55 + "\n")

    output_path = train()
    update_finbert_to_use_finetuned()