# Medical Triage Text Classifier — Specialty Prediction from Clinical Notes

Predicts the correct **medical specialty** (e.g. Cardiology, Neurology, Orthopedics) a patient should be triaged to, based on free-text clinical descriptions / transcriptions. Two models are trained and compared: a **Bidirectional LSTM with Attention** (trained from scratch) and a **fine-tuned BioBERT** transformer.

---

## 1. Overview

| | |
|---|---|
| **Task** | Multi-class text classification (medical specialty routing / triage) |
| **Input** | Free-text clinical transcription / symptom description |
| **Output** | One of 6 medical specialties |
| **Models** | BiLSTM + Attention (from scratch) · Fine-tuned BioBERT |
| **Framework** | PyTorch, HuggingFace Transformers |
| **Best result** | **BioBERT — 85.94% test accuracy, 0.8585 weighted F1** |

---

## 2. Data Sources

**Pipeline for building the dataset:**
1. Load `mtsamples.csv` (4,999 raw records).
2. Normalize specialty names (e.g. merge "Cardiovascular / Pulmonary" → "Cardiology", "Neurosurgery" → "Neurology").
3. Drop administrative / non-clinical categories that carry no symptom signal (Discharge Summary, Office Notes, Lab Medicine, Surgery, Radiology, etc.) → **2,390 clinical rows remain across 21 specialties**.
4. Keep only specialties with **≥ 100 samples** to ensure the model has enough signal per class → **1,660 samples across 6 specialties**.

### Final class distribution (after filtering)

| Specialty | Samples |
|---|---:|
| Orthopedics | 423 |
| Cardiology | 372 |
| Neurology | 317 |
| Gastroenterology | 230 |
| Obstetrics / Gynecology | 160 |
| Urology | 158 |
| **Total** | **1,660** |

### Text length statistics (words per sample)

| Stat | Value |
|---|---:|
| Mean | 465.4 |
| Std Dev | 316.2 |
| Min | 2 |
| 25th percentile | 234.0 |
| Median | 399.5 |
| 75th percentile | 640.2 |
| Max | 2,460 |

### EDA — Specialty Distribution & Text Length

<img width="1717" height="523" alt="image" src="https://github.com/user-attachments/assets/63c1868b-8601-4fd2-965c-abfa0f8f9dc5" />


---

## 3. Preprocessing

Applied to the text used by the BiLSTM (BERT uses its own tokenizer on raw text):

1. Lowercase everything
2. Strip dosage patterns (`50mg`, `2ml`, etc.) and standalone numbers
3. Remove special characters (hyphens in compound words preserved)
4. Tokenize (NLTK `word_tokenize`)
5. Remove stopwords — **except** clinically meaningful ones kept on purpose: `no, not, without, with, right, left, upper, lower, above, below, after, before, during, over, under`
6. Lemmatize (WordNet)

## 4. Train / Validation / Test Split

Stratified split preserving class balance: **70% / 15% / 15%**

| Split | Samples |
|---|---:|
| Train | 1,162 |
| Validation | 249 |
| Test | 249 |

---

## 5. Models

### 5.1 BiLSTM + Attention (trained from scratch)

| Hyperparameter | Value |
|---|---|
| Vocabulary size | 13,194 |
| Embedding dim | 256 |
| Hidden dim | 512 (×2 for bidirectional) |
| LSTM layers | 2 |
| Max sequence length | 256 tokens |
| Dropout | 0.3 |
| Attention | Additive attention over LSTM outputs |
| Total parameters | 13,362,183 (all trainable) |
| Optimizer | AdamW, lr = 3e-4, weight decay = 1e-2 |
| LR schedule | Cosine annealing |
| Loss | Cross-entropy with squared-inverse-frequency class weights (boosts minority classes like Neurology / Urology) |
| Epochs | Up to 30, early stopping (patience = 6) — stopped at **epoch 14** |

### 5.2 Fine-tuned BioBERT

| Hyperparameter | Value |
|---|---|
| Base model | `dmis-lab/biobert-base-cased-v1.2` (falls back to `bert-base-uncased` if unavailable) |
| Fine-tuning | Full — all 12 transformer layers trainable |
| Max sequence length | 128 tokens |
| Batch size | 16 |
| Total parameters | 108,708,102 (100% trainable) |
| Optimizer | AdamW with weight-decay grouping (no decay on bias / LayerNorm) |
| LR schedule | Linear warmup (10% of steps) + linear decay, lr = 2e-5 |
| Epochs | Up to 10, early stopping (patience = 3) — stopped at **epoch 7** |
| Classification head | `[CLS]` → Dropout → Linear(hidden→512) → LayerNorm → ReLU → Dropout → Linear(512→6) |

---

## 6. Results

### 6.1 Model Comparison Summary

| Model | Accuracy | F1 (Macro) | F1 (Weighted) | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| BiLSTM | 0.8112 | 0.8178 | 0.8120 | 0.8167 | 0.8112 |
| **Fine-tuned BERT (BioBERT)** | **0.8594** | **0.8688** | **0.8585** | **0.8630** | **0.8594** |

BioBERT outperforms the from-scratch BiLSTM by **~4.8 points of accuracy** and **~5.1 points of macro F1**, confirming the value of biomedical domain pretraining for this task.

<img width="1743" height="516" alt="image" src="https://github.com/user-attachments/assets/02a85904-bc43-40d9-bebf-d95186bb4398" />


### 6.2 BiLSTM — Training Curves & Test Performance

<img width="1721" height="485" alt="image" src="https://github.com/user-attachments/assets/c94fba73-125c-4d14-aa86-21fa7cf7bae8" />


**Test accuracy: 81.12% | Weighted F1: 0.8120**

| Specialty | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardiology | 0.9412 | 0.8571 | 0.8972 | 56 |
| Gastroenterology | 0.8235 | 0.8000 | 0.8116 | 35 |
| Neurology | 0.6939 | 0.7234 | 0.7083 | 47 |
| Obstetrics / Gynecology | 0.7419 | 0.9583 | 0.8364 | 24 |
| Orthopedics | 0.8033 | 0.7656 | 0.7840 | 64 |
| Urology | 0.8696 | 0.8696 | 0.8696 | 23 |
| **Macro avg** | 0.8122 | 0.8290 | 0.8178 | 249 |
| **Weighted avg** | 0.8167 | 0.8112 | 0.8120 | 249 |

<img width="1085" height="831" alt="image" src="https://github.com/user-attachments/assets/c905f730-1c14-410e-a4b7-4bdd723717c8" />


### 6.3 BioBERT — Training Curves & Test Performance

<img width="1538" height="397" alt="image" src="https://github.com/user-attachments/assets/e7104f65-894b-4198-8da2-b9971fe7aff2" />


**Test accuracy: 85.94% | Weighted F1: 0.8585**

| Specialty | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Cardiology | 0.9643 | 0.9643 | 0.9643 | 56 |
| Gastroenterology | 0.8857 | 0.8857 | 0.8857 | 35 |
| Neurology | 0.7170 | 0.8085 | 0.7600 | 47 |
| Obstetrics / Gynecology | 0.8889 | 1.0000 | 0.9412 | 24 |
| Orthopedics | 0.8679 | 0.7188 | 0.7863 | 64 |
| Urology | 0.8400 | 0.9130 | 0.8750 | 23 |
| **Macro avg** | 0.8606 | 0.8817 | 0.8688 | 249 |
| **Weighted avg** | 0.8630 | 0.8594 | 0.8585 | 249 |

<img width="1037" height="820" alt="image" src="https://github.com/user-attachments/assets/3d95d2a3-11cc-479e-9ef4-d4576428119c" />

---

## 7. Requirements

```
torch torchvision torchaudio
transformers>=4.41.0
datasets
scikit-learn
pandas numpy matplotlib seaborn
tqdm
nltk
kaggle
accelerate
sentencepiece
wordcloud
```
