# %% Cell 0
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# %% Cell 1
# ============================================================
# CELL 1: Install all required libraries
# Run this cell first. Restart runtime after installation.
# ============================================================

import subprocess, sys

packages = [
    "torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu",
    "transformers>=4.41.0",
    "datasets",
    "scikit-learn",
    "pandas numpy matplotlib seaborn",
    "tqdm",
    "nltk",
    "kaggle",
    "accelerate",
    "sentencepiece",
    "wordcloud"
]

for pkg in packages:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkg.split(), check=False)

print(" All packages installed successfully!")
print("️  If running on fresh Colab/Kaggle — restart the runtime now, then continue from Cell 2.")

# %% Cell 2
# ============================================================
# CELL 2: Imports & global configuration
# ============================================================

import os, re, json, warnings, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# HuggingFace Transformers
from transformers import (
    AutoTokenizer, AutoModel,
    BertTokenizer, BertModel,
    get_linear_schedule_with_warmup
)

# Download NLTK data
for resource in ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger",
                 "punkt_tab"]:
    nltk.download(resource, quiet=True)

# Reproducibility
import random
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"️  Device: {DEVICE}")
print(f" PyTorch version: {torch.__version__}")

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 80)

# Colour palette for plots
PALETTE = sns.color_palette("husl", 20)
sns.set_theme(style="whitegrid", font_scale=1.1)

print(" Libraries loaded and environment configured.")

# %% Cell 3
# ============================================================
# CELL 3: Download datasets from Kaggle
#
# SETUP (one-time):
#   1. Go to https://www.kaggle.com/settings → API → Create New Token
#   2. Save kaggle.json to ~/.kaggle/kaggle.json
#   OR paste your credentials below:
# ============================================================

# Option A — Auto-detect kaggle.json
KAGGLE_JSON_PATH = os.path.expanduser("~/.kaggle/kaggle.json")

# Option B — Paste credentials manually (uncomment if needed)
# os.makedirs(os.path.expanduser("~/.kaggle"), exist_ok=True)
# with open(KAGGLE_JSON_PATH, "w") as f:
#     json.dump({"username": "YOUR_USERNAME", "key": "YOUR_API_KEY"}, f)
# os.chmod(KAGGLE_JSON_PATH, 0o600)

DATA_DIR = "./data"
os.makedirs(DATA_DIR, exist_ok=True)

import subprocess

datasets = [
    ("tboyle10/medicaltranscriptions",           "medical_transcriptions"),
    ("paultimothymooney/medical-speech-transcription-and-intent", "medical_speech"),
]

for dataset_slug, folder in datasets:
    out_path = os.path.join(DATA_DIR, folder)
    if not os.path.exists(out_path):
        print(f" Downloading: {dataset_slug} ...")
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_slug,
             "-p", out_path, "--unzip"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"    Downloaded to {out_path}")
        else:
            print(f"    Error: {result.stderr[:200]}")
            print("   → Switching to synthetic fallback data for demo.")
    else:
        print(f"    Already present: {out_path}")

print("\n Data directory contents:")
for root, dirs, files in os.walk(DATA_DIR):
    level = root.replace(DATA_DIR, '').count(os.sep)
    indent = ' ' * 2 * level
    print(f"{indent}{os.path.basename(root)}/")
    subindent = ' ' * 2 * (level + 1)
    for f in files[:5]:
        print(f"{subindent}{f}")

# %% Cell 4
# ============================================================
# CELL 4: Load BOTH datasets, normalise specialties, combine
# ============================================================

# ── Speech intent → specialty mapping ───────────────────────
SPEECH_SPECIALTY_MAP = {
    "Bones":                      "Orthopedics",
    "Cardiovascular":             "Cardiology",
    "Dermatology":                "Dermatology",
    "Ear, Nose and Throat":       "ENT - Otolaryngology",
    "Gastrointestinal":           "Gastroenterology",
    "Respiratory":                "Pulmonology",
    "Urology":                    "Urology",
    "Neurology":                  "Neurology",
    "Psychiatry / Mental Health": "Psychiatry / Psychology",
    "Ophthalmology":              "Ophthalmology",
    "Endocrinology":              "Endocrinology",
    "Hematology":                 "Hematology - Oncology",
    "Oncology":                   "Hematology - Oncology",
    "Pediatric":                  "Pediatrics - Neonatal",
    "Obstetrics / Gynecology":    "Obstetrics / Gynecology",
    "Rheumatology":               "Rheumatology",
    "Immunology / Allergy":       "Allergy / Immunology",
}

# ── Normalise mtsamples specialty names ──────────────────────
TRANSCRIPTION_SPECIALTY_MAP = {
    "Cardiovascular / Pulmonary": "Cardiology",
    "Orthopedic":                 "Orthopedics",
    "Neurosurgery":               "Neurology",
    "Physical Medicine - Rehab":  "Orthopedics",
    "Cosmetic / Plastic Surgery": "Surgery",
    "Podiatry":                   "Orthopedics",
    "Sleep Medicine":             "Pulmonology",
}

# ── Drop categories with NO useful symptom signal ────────────
# Admin/procedural: model cannot learn to predict these from symptoms
# Surgery/Radiology/General Medicine: too broad or procedure-based,
#   patient descriptions don't distinguish them from clinical specialties
SKIP_SPECIALTIES = {
    # Administrative — no symptom content
    "Consult - History and Phy.",
    "SOAP / Chart / Progress Notes",
    "Discharge Summary",
    "Letters",
    "IME-QME-Work Comp etc.",
    "Office Notes",
    "Lab Medicine - Pathology",
    "Autopsy",
    "Diets and Nutritions",
    "Chiropractic",
    "Speech - Language",
    "Bariatrics",
    # Too broad / procedure-based — symptoms don't map cleanly
    "Surgery",
    "Radiology",
    "General Medicine",
}


def load_medical_transcriptions(data_dir):
    csv_path = os.path.join(data_dir, "medical_transcriptions", "mtsamples.csv")
    if not os.path.exists(csv_path):
        print("️  mtsamples.csv not found.")
        return None
    df = pd.read_csv(csv_path)
    print(f" Loaded Medical Transcriptions raw: {df.shape}")

    df["medical_specialty"] = df["medical_specialty"].str.strip()
    df["medical_specialty"] = df["medical_specialty"].replace(TRANSCRIPTION_SPECIALTY_MAP)
    before = len(df)
    df = df[~df["medical_specialty"].isin(SKIP_SPECIALTIES)].copy()
    print(f"   Removed {before - len(df)} non-clinical rows → {len(df)} remain")
    print(f"   Remaining specialties: {sorted(df['medical_specialty'].unique())}")
    return df


def load_medical_speech(data_dir):
    speech_dir = os.path.join(data_dir, "medical_speech")
    if not os.path.exists(speech_dir):
        print("️  Medical speech directory not found.")
        return None

    df_speech = None
    for fname in ["validate_cleaned.csv", "overview-of-recordings.csv",
                  "medical_speech.csv", "recordings.csv"]:
        fpath = os.path.join(speech_dir, fname)
        if os.path.exists(fpath):
            df_speech = pd.read_csv(fpath)
            print(f" Loaded Medical Speech '{fname}': {df_speech.shape}")
            break

    if df_speech is None:
        rows = []
        scan_root = os.path.join(speech_dir, "recordings")
        if not os.path.exists(scan_root):
            scan_root = speech_dir
        for category in os.listdir(scan_root):
            cat_path = os.path.join(scan_root, category)
            if os.path.isdir(cat_path):
                for fn in os.listdir(cat_path):
                    if fn.endswith(".txt"):
                        with open(os.path.join(cat_path, fn), "r", errors="ignore") as fh:
                            text = fh.read().strip()
                        if text:
                            rows.append({"phrase": text, "prompt": category})
        if rows:
            df_speech = pd.DataFrame(rows)
            print(f" Loaded speech from sub-dirs: {df_speech.shape}")

    if df_speech is None:
        print("️  Could not load Medical Speech dataset.")
        return None

    text_col = next((c for c in ["phrase", "text", "transcription", "description"]
                     if c in df_speech.columns), None)
    cat_col  = next((c for c in ["prompt", "category", "intent", "label"]
                     if c in df_speech.columns), None)

    if text_col is None or cat_col is None:
        print(f"️  Cannot detect text/category columns. Found: {df_speech.columns.tolist()}")
        return None

    df_norm = df_speech[[text_col, cat_col]].dropna().copy()
    df_norm.columns = ["description", "raw_category"]
    df_norm["medical_specialty"] = df_norm["raw_category"].map(SPEECH_SPECIALTY_MAP)
    df_norm = df_norm[df_norm["medical_specialty"].notna()].copy()
    df_norm = df_norm[df_norm["description"].str.split().str.len() >= 8].copy()
    df_norm = df_norm[["description", "medical_specialty"]].reset_index(drop=True)
    print(f" Speech normalised: {df_norm.shape}")
    return df_norm


def generate_synthetic_dataset(n=3000):
    np.random.seed(SEED)
    specialty_templates = {
        "Cardiology": [
            "Patient presents with chest pain radiating to left arm, shortness of breath, palpitations, diaphoresis.",
            "Complains of pressure in the chest and nausea for the past 2 hours, history of hypertension.",
            "Recurring episodes of rapid heartbeat and dizziness on exertion, palpitations noted.",
            "Ankle swelling, dyspnea on climbing stairs, orthopnea, paroxysmal nocturnal dyspnea.",
        ],
        "Neurology": [
            "Sudden severe headache described as worst of life, neck stiffness, photophobia, vomiting.",
            "Unilateral facial drooping, speech slurring, arm weakness onset 45 minutes ago, FAST positive.",
            "Recurrent migraines with visual aura, unilateral throbbing pain lasting 4-6 hours.",
            "Tremor in right hand at rest, shuffling gait, masked facies, cogwheel rigidity.",
        ],
        "Orthopedics": [
            "Right knee pain and swelling after sports injury, inability to bear weight, positive McMurray.",
            "Low back pain radiating to left leg below knee, worse on sitting, positive straight leg raise.",
            "Hip pain limiting ambulation, crepitus on movement, morning stiffness lasting over an hour.",
            "Shoulder pain after fall, limited range of motion, positive drop arm test.",
        ],
        "Gastroenterology": [
            "Epigastric pain relieved by antacids, nocturnal symptoms, coffee ground vomiting.",
            "Bloody diarrhea, 8 stools per day, abdominal cramping, weight loss, fever.",
            "Jaundice with pale stools, dark urine, right upper quadrant pain, pruritus.",
            "Rectal bleeding on defecation, change in bowel habits, family history of colorectal cancer.",
        ],
        "Pulmonology": [
            "Progressive shortness of breath, productive cough with purulent sputum, fever, pleuritic pain.",
            "Wheezing, accessory muscle use, SpO2 88 percent on room air, peak flow reduced by 50 percent.",
            "Hemoptysis with night sweats and weight loss, positive tuberculin test.",
            "Chronic dyspnea, barrel chest, pursed lip breathing, decreased air entry bilaterally.",
        ],
        "Psychiatry / Psychology": [
            "Persistent low mood, anhedonia, insomnia, poor concentration, hopelessness for 6 weeks.",
            "Auditory hallucinations commanding self-harm, disorganized speech, paranoid ideation.",
            "Panic attacks with palpitations, hyperventilation, chest tightness, fear of dying.",
            "Elevated mood, decreased sleep, grandiosity, excessive spending, pressured speech.",
        ],
        "Dermatology": [
            "Pruritic erythematous scaly plaques on elbows and knees, nail pitting, family history of psoriasis.",
            "Rapidly growing pigmented lesion with irregular border, variegated colour, bleeding on contact.",
            "Widespread urticaria after eating shellfish, angioedema of lips, throat tightness.",
            "Vesicular dermatomal rash with severe burning pain, allodynia, preceding flu-like illness.",
        ],
        "Endocrinology": [
            "Polydipsia, polyuria, blurred vision, weight loss despite normal appetite, fasting glucose 380.",
            "Weight gain, cold intolerance, constipation, bradycardia, dry skin, hair loss.",
            "Heat intolerance, tremor, weight loss, exophthalmos, palpitations, neck swelling.",
            "Central obesity, purple striae, buffalo hump, hypertension, easy bruising, moon face.",
        ],
        "Urology": [
            "Severe colicky flank pain radiating to groin with hematuria, nausea and vomiting.",
            "Dysuria, urinary frequency, suprapubic pain, cloudy malodorous urine, low-grade fever.",
            "Painless hematuria in elderly male smoker, no dysuria, progressive for 3 months.",
            "Acute urinary retention, unable to void for 12 hours, lower abdominal distension and pain.",
        ],
        "Ophthalmology": [
            "Sudden painless vision loss in right eye described as curtain coming down, floaters preceding.",
            "Red painful eye, photophobia, ciliary flush, decreased vision, history of ankylosing spondylitis.",
            "Gradual bilateral vision loss, glare, halos around lights, difficulty with night driving.",
            "IOP 36 mmHg, cupped disc, arcuate visual field defect, family history of glaucoma.",
        ],
    }
    rows = []
    noise = ["", " Patient also reports fatigue.", " No known drug allergies.",
             " Vitals stable.", " History of hypertension.", " Non-smoker."]
    for specialty, templates in specialty_templates.items():
        per_specialty = n // len(specialty_templates)
        for i in range(per_specialty):
            text = templates[i % len(templates)] + np.random.choice(noise)
            rows.append({"description": text, "medical_specialty": specialty})
    df = pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)
    print(f" Generated synthetic dataset: {df.shape}")
    return df


# ── Load ─────────────────────────────────────────────────────
df_transcriptions = load_medical_transcriptions(DATA_DIR)
df_speech_norm    = load_medical_speech(DATA_DIR)

# ── Combine ──────────────────────────────────────────────────
combined_parts = []

if df_transcriptions is not None:
    keep_cols = ["description", "medical_specialty"]
    if "transcription" in df_transcriptions.columns:
        keep_cols.append("transcription")
    combined_parts.append(df_transcriptions[keep_cols].copy())

if df_speech_norm is not None:
    combined_parts.append(df_speech_norm)

if combined_parts:
    df_raw = pd.concat(combined_parts, ignore_index=True)
    n_trans  = len(combined_parts[0]) if df_transcriptions is not None else 0
    n_speech = len(df_speech_norm)    if df_speech_norm    is not None else 0
    print(f"\n Combined dataset: {df_raw.shape}")
    print(f"   ├─ Transcriptions (clinical only) : {n_trans:,}")
    print(f"   └─ Speech                         : {n_speech:,}")
else:
    print("️  No Kaggle data found — using synthetic fallback.")
    df_raw = generate_synthetic_dataset(n=3000)

print(f"\n Total samples     : {len(df_raw):,}")
print(f" Unique specialties: {df_raw['medical_specialty'].nunique()}")
print(f"\n️  Specialty distribution:")
print(df_raw["medical_specialty"].value_counts().to_string())

# %% Cell 5
# ============================================================
# CELL 5: EDA — per-row text selection + distribution plots
# ============================================================

LABEL_COL = "medical_specialty"

# Per-row: use full transcription (>=20 words) when available,
# fall back to description. Gives maximum signal from mtsamples.
if "transcription" in df_raw.columns:
    def _pick_text(row):
        t = row.get("transcription", "")
        if isinstance(t, str) and len(t.split()) >= 20:
            return t
        d = row.get("description", "")
        return d if isinstance(d, str) else ""
    df_raw = df_raw.copy()
    df_raw["_text"] = df_raw.apply(_pick_text, axis=1)
    TEXT_COL = "_text"
    n_trans = (df_raw["transcription"].notna() &
               df_raw["transcription"].str.split().str.len().fillna(0).ge(20)).sum()
    print(f"Per-row text: {n_trans:,} using transcription, {len(df_raw)-n_trans:,} using description")
else:
    TEXT_COL = "description" if "description" in df_raw.columns else df_raw.columns[0]
    print(f"Text column: {TEXT_COL}")

df = df_raw[[TEXT_COL, LABEL_COL]].dropna().copy()
df.rename(columns={TEXT_COL: "text", LABEL_COL: "specialty"}, inplace=True)
df["specialty"] = df["specialty"].str.strip()
df = df[df["text"].str.strip().str.len() > 10].copy()

# ── Class size filter ──────────────────────────────────────────
# Drop specialties with < MIN_SAMPLES total samples.
# Tiny classes (< 100) hurt accuracy on ALL other classes because:
#   1. The model cannot learn reliable patterns from < 100 examples
#   2. Their mis-predictions add noise to the confusion matrix
#   3. Class weights needed to compensate hurt majority-class learning
MIN_SAMPLES = 100
TOP_N       = 15    # consider top-15 then apply size filter

all_counts      = df["specialty"].value_counts()
top_spc         = all_counts.head(TOP_N)
valid_spc       = top_spc[top_spc >= MIN_SAMPLES].index.tolist()
dropped_spc     = [s for s in top_spc.index if s not in valid_spc]
df = df[df["specialty"].isin(valid_spc)].copy()

print(f"\nSpecialties kept (>={MIN_SAMPLES} samples): {len(valid_spc)}")
if dropped_spc:
    print(f"Dropped (too few samples): {dropped_spc}")
print(f"Total samples after filter: {len(df):,}")
print("\nClass distribution:")
print(df["specialty"].value_counts())

# ---- Plot 1: Class Distribution ----
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
counts = df["specialty"].value_counts()
axes[0].barh(counts.index, counts.values,
             color=sns.color_palette("husl", len(counts)))
axes[0].set_xlabel("Number of Samples")
axes[0].set_title("Specialty Distribution (>={} samples)".format(MIN_SAMPLES),
                  fontsize=13, fontweight="bold")
axes[0].invert_yaxis()

# ---- Plot 2: Text Length Distribution ----
df["text_len"] = df["text"].str.split().str.len()
axes[1].hist(df["text_len"].clip(upper=800), bins=50,
             color="steelblue", edgecolor="white")
axes[1].axvline(df["text_len"].median(), color="red", linestyle="--",
                label=f'Median: {df["text_len"].median():.0f}')
axes[1].set_xlabel("Word Count")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Text Length Distribution", fontsize=13, fontweight="bold")
axes[1].legend()

plt.tight_layout()
plt.savefig("eda_overview.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nText length stats:")
print(df["text_len"].describe().round(1))

# %% Cell 6
# ============================================================
# CELL 6: Text Preprocessing
#   1. Lowercase
#   2. Remove punctuation & special chars
#   3. Tokenize
#   4. Remove stopwords (keep medical terms)
#   5. Lemmatize
# ============================================================

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words("english"))

# Preserve medically important words that overlap with stopwords
MEDICAL_KEEP = {
    "no", "not", "without", "with", "right", "left", "upper", "lower",
    "above", "below", "after", "before", "during", "over", "under"
}
stop_words = stop_words - MEDICAL_KEEP


def preprocess_text(text: str) -> str:
    """Full NLP preprocessing pipeline for medical text."""
    if not isinstance(text, str):
        return ""

    # Lowercase
    text = text.lower()

    # Remove dosage patterns (e.g., 50mg, 2x/day) but keep the word
    text = re.sub(r"\d+(\.\d+)?\s*(mg|ml|mmhg|kg|g|%|mcg|iu|u)", " ", text)

    # Remove standalone numbers
    text = re.sub(r"\b\d+\b", " ", text)

    # Remove special characters but keep hyphens in compound words
    text = re.sub(r"[^a-z\s\-]", " ", text)
    text = re.sub(r"-+", " ", text)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords and short tokens
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]

    # Lemmatize
    tokens = [lemmatizer.lemmatize(t) for t in tokens]

    return " ".join(tokens)


print(" Preprocessing texts...")
df["clean_text"] = df["text"].apply(preprocess_text)

# Demonstrate preprocessing
idx = 0
print("\n Sample Before:")
print(" ", df.iloc[idx]["text"][:300])
print("\n Sample After:")
print(" ", df.iloc[idx]["clean_text"][:300])

# Remove empty texts after preprocessing
df = df[df["clean_text"].str.len() > 10].copy()
print(f"\n Samples after preprocessing: {len(df)}")

# %% Cell 7
# ============================================================
# CELL 7: Encode labels and create stratified splits
#         Train: 70%  |  Validation: 15%  |  Test: 15%
# ============================================================

label_encoder = LabelEncoder()
df["label"] = label_encoder.fit_transform(df["specialty"])

NUM_CLASSES = len(label_encoder.classes_)
CLASS_NAMES = list(label_encoder.classes_)

print(f"️  Number of classes: {NUM_CLASSES}")
print(" Class mapping:")
for i, name in enumerate(CLASS_NAMES):
    print(f"   {i:2d} → {name}")

# Stratified train/val/test split
X = df["clean_text"].values
X_raw = df["text"].values      # kept for BERT (which does its own tokenization)
y = df["label"].values

X_train, X_temp, y_train, y_temp, X_raw_train, X_raw_temp = train_test_split(
    X, y, X_raw, test_size=0.30, stratify=y, random_state=SEED
)

X_val, X_test, y_val, y_test, X_raw_val, X_raw_test = train_test_split(
    X_temp, y_temp, X_raw_temp, test_size=0.50, stratify=y_temp, random_state=SEED
)

print(f"\n Split sizes:")
print(f"   Train      : {len(X_train):5d} samples")
print(f"   Validation : {len(X_val):5d} samples")
print(f"   Test       : {len(X_test):5d} samples")

# Class balance in splits
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
for ax, (split_y, title) in zip(
    axes,
    [(y_train, "Train"), (y_val, "Validation"), (y_test, "Test")]
):
    counts = Counter(split_y)
    ax.bar([CLASS_NAMES[k] for k in sorted(counts)],
           [counts[k] for k in sorted(counts)],
           color=sns.color_palette("husl", NUM_CLASSES))
    ax.set_title(f"{title} Split Distribution", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.set_ylabel("Count")

plt.tight_layout()
plt.savefig("split_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Cell 8
# ============================================================
# CELL 8: Build vocabulary and integer-encode sequences
#         for the LSTM model
# ============================================================

from collections import Counter as WordCounter

def build_vocab(texts, min_freq=1):
    counter = WordCounter()
    for text in texts:
        counter.update(text.split())
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def encode_text(text, vocab, max_len):
    tokens = text.split()[:max_len]
    ids    = [vocab.get(t, vocab["<UNK>"]) for t in tokens]
    ids    = ids + [vocab["<PAD>"]] * (max_len - len(ids))
    return ids


MAX_LEN    = 256       # increased from 128 — captures more of each note
VOCAB      = build_vocab(X_train, min_freq=1)
VOCAB_SIZE = len(VOCAB)

print(f" Vocabulary size: {VOCAB_SIZE:,}")
print(f" Max sequence length: {MAX_LEN}")

X_train_enc = np.array([encode_text(t, VOCAB, MAX_LEN) for t in X_train])
X_val_enc   = np.array([encode_text(t, VOCAB, MAX_LEN) for t in X_val])
X_test_enc  = np.array([encode_text(t, VOCAB, MAX_LEN) for t in X_test])

print(f"\n Encoded shapes:")
print(f"   X_train_enc : {X_train_enc.shape}")
print(f"   X_val_enc   : {X_val_enc.shape}")
print(f"   X_test_enc  : {X_test_enc.shape}")

coverage = sum(1 for l in [len(t.split()) for t in X_train] if l <= MAX_LEN) / len(X_train)
print(f"\n {coverage*100:.1f}% of training texts fit within MAX_LEN={MAX_LEN}")

# %% Cell 9
# ============================================================
# CELL 9: PyTorch Dataset & DataLoader classes
# ============================================================

class MedicalTextDataset(Dataset):
    """Generic dataset for integer-encoded medical text sequences."""

    def __init__(self, encoded_texts, labels):
        self.texts  = torch.tensor(encoded_texts, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]


BATCH_SIZE = 32

train_dataset = MedicalTextDataset(X_train_enc, y_train)
val_dataset   = MedicalTextDataset(X_val_enc,   y_val)
test_dataset  = MedicalTextDataset(X_test_enc,  y_test)

train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader    = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
test_loader   = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

print(f" DataLoaders created:")
print(f"   Train batches : {len(train_loader)}")
print(f"   Val batches   : {len(val_loader)}")
print(f"   Test batches  : {len(test_loader)}")

# Sanity-check one batch
for batch_x, batch_y in train_loader:
    print(f"\n Sample batch → X: {batch_x.shape}, y: {batch_y.shape}")
    break

# %% Cell 10
# ============================================================
# CELL 10: Bidirectional LSTM with Attention classifier
# ============================================================

class AttentionLayer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim * 2, 1)

    def forward(self, lstm_out):
        scores  = self.attn(lstm_out).squeeze(-1)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        context = (lstm_out * weights).sum(dim=1)
        return context, weights.squeeze(-1)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim,
                 num_layers, num_classes, dropout=0.3):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.dropout    = nn.Dropout(dropout)
        self.lstm       = nn.LSTM(
            embed_dim, hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attention  = AttentionLayer(hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.fc1        = nn.Linear(hidden_dim * 2, 512)
        self.fc2        = nn.Linear(512, num_classes)
        self.relu       = nn.ReLU()

    def forward(self, x):
        embedded            = self.dropout(self.embedding(x))
        lstm_out, _         = self.lstm(embedded)
        context, _          = self.attention(lstm_out)
        context             = self.layer_norm(context)
        out                 = self.dropout(self.relu(self.fc1(context)))
        return self.fc2(out)


EMBED_DIM  = 256   # was 128
HIDDEN_DIM = 512   # was 256
NUM_LAYERS = 2

lstm_model = BiLSTMClassifier(
    vocab_size  = VOCAB_SIZE,
    embed_dim   = EMBED_DIM,
    hidden_dim  = HIDDEN_DIM,
    num_layers  = NUM_LAYERS,
    num_classes = NUM_CLASSES,
    dropout     = 0.3
).to(DEVICE)

total_params = sum(p.numel() for p in lstm_model.parameters())
trainable    = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
print(" BiLSTM Model Architecture:")
print(lstm_model)
print(f"\n Total parameters     : {total_params:,}")
print(f" Trainable parameters : {trainable:,}")

# %% Cell 11
# ============================================================
# CELL 11: Training / evaluation loops + metrics tracking
# ============================================================

def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for batch_x, batch_y in loader:
        batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)

        optimizer.zero_grad()
        logits = model(batch_x)
        loss   = criterion(logits, batch_y)
        loss.backward()

        # Gradient clipping — essential for LSTMs
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(batch_y)
        preds       = logits.argmax(dim=1)
        correct    += (preds == batch_y).sum().item()
        total      += len(batch_y)

    return total_loss / total, correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            logits = model(batch_x)
            loss   = criterion(logits, batch_y)

            total_loss += loss.item() * len(batch_y)
            preds       = logits.argmax(dim=1)
            correct    += (preds == batch_y).sum().item()
            total      += len(batch_y)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())

    avg_loss = total_loss / total
    accuracy = correct / total
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def plot_training_curves(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))

    axes[0].plot(history["train_loss"],  label="Train",  color="steelblue")
    axes[0].plot(history["val_loss"],    label="Val",    color="tomato")
    axes[0].set_title(f"{model_name} — Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(history["train_acc"],   label="Train",  color="steelblue")
    axes[1].plot(history["val_acc"],     label="Val",    color="tomato")
    axes[1].set_title(f"{model_name} — Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(f"{model_name.lower().replace(' ', '_')}_curves.png",
                dpi=150, bbox_inches="tight")
    plt.show()


print(" Training utilities defined.")

# %% Cell 12
# ============================================================
# CELL 12: Train BiLSTM with early stopping
# ============================================================

LSTM_EPOCHS = 30
LSTM_LR     = 3e-4
PATIENCE    = 6

# ── Stronger class weighting for minority classes ─────────────
# Use squared-inverse-frequency: minority classes get exponentially
# more weight, fixing the recall problem on small classes like
# Neurology and ENT.
class_counts         = np.bincount(y_train)
class_weights        = (1.0 / class_counts.astype(float)) ** 1.5   # was ** 1.0
class_weights        = class_weights / class_weights.sum() * NUM_CLASSES
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(DEVICE)
criterion            = nn.CrossEntropyLoss(weight=class_weights_tensor)

lstm_optimizer = optim.AdamW(lstm_model.parameters(), lr=LSTM_LR, weight_decay=1e-2)
lstm_scheduler = optim.lr_scheduler.CosineAnnealingLR(
    lstm_optimizer, T_max=LSTM_EPOCHS, eta_min=1e-5
)

lstm_history = {"train_loss": [], "val_loss": [],
                "train_acc":  [], "val_acc":  []}
best_val_loss  = float("inf")
patience_count = 0

print(f"Training BiLSTM for up to {LSTM_EPOCHS} epochs on {DEVICE}")
print(f"   Class samples : {class_counts}")
print(f"   Class weights : {class_weights.round(3)}")
print("=" * 65)
print(f"{{'Epoch':>5}} | {{'Train Loss':>10}} | {{'Train Acc':>9}} "
      f"| {{'Val Loss':>8}} | {{'Val Acc':>7}}")
print("-" * 65)

for epoch in range(1, LSTM_EPOCHS + 1):
    tr_loss, tr_acc = train_epoch(lstm_model, train_loader, lstm_optimizer, criterion)
    vl_loss, vl_acc, _, _ = evaluate(lstm_model, val_loader, criterion)

    lstm_scheduler.step()
    lstm_history["train_loss"].append(tr_loss)
    lstm_history["val_loss"].append(vl_loss)
    lstm_history["train_acc"].append(tr_acc)
    lstm_history["val_acc"].append(vl_acc)

    marker = " *" if vl_loss < best_val_loss else ""
    print(f"{epoch:>5} | {tr_loss:>10.4f} | {tr_acc:>9.4f} "
          f"| {vl_loss:>8.4f} | {vl_acc:>7.4f}{marker}")

    if vl_loss < best_val_loss:
        best_val_loss  = vl_loss
        torch.save(lstm_model.state_dict(), "best_lstm_model.pt")
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

print("=" * 65)
print(f"Best val loss: {best_val_loss:.4f}")
lstm_model.load_state_dict(torch.load("best_lstm_model.pt", map_location=DEVICE))
plot_training_curves(lstm_history, "BiLSTM")

# %% Cell 13
# ============================================================
# CELL 13: Full evaluation of BiLSTM on held-out test set
# ============================================================

_, lstm_test_acc, lstm_preds, lstm_true = evaluate(lstm_model, test_loader, criterion)

print("━" * 60)
print(f"   BiLSTM Test Accuracy: {lstm_test_acc:.4f} ({lstm_test_acc*100:.2f}%)")
print("━" * 60)

lstm_f1 = f1_score(lstm_true, lstm_preds, average="weighted")
print(f"   Weighted F1: {lstm_f1:.4f}")

print("\n Classification Report:")
print(classification_report(
    lstm_true, lstm_preds,
    target_names=CLASS_NAMES,
    digits=4
))

# Confusion Matrix
cm = confusion_matrix(lstm_true, lstm_preds)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title("BiLSTM — Confusion Matrix (Test Set)", fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted", fontsize=12)
ax.set_ylabel("True",      fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("lstm_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Cell 14
# ============================================================
# CELL 14: Load pre-trained BioBERT (or fallback to bert-base)
#
# BioBERT: https://github.com/dmis-lab/biobert
#   Model Hub: "dmis-lab/biobert-base-cased-v1.2"
#
# Falls back to "bert-base-uncased" if BioBERT unavailable.
# ============================================================

from transformers import AutoTokenizer, AutoModel

BIOBERT_MODEL = "dmis-lab/biobert-base-cased-v1.2"  # Primary
FALLBACK_MODEL = "bert-base-uncased"                 # Fallback

print(f" Loading tokenizer from: {BIOBERT_MODEL}")
try:
    bert_tokenizer = AutoTokenizer.from_pretrained(BIOBERT_MODEL)
    BERT_MODEL_NAME = BIOBERT_MODEL
    print(" BioBERT tokenizer loaded!")
except Exception as e:
    print(f"️  BioBERT unavailable ({e.__class__.__name__}). Falling back to {FALLBACK_MODEL}.")
    bert_tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
    BERT_MODEL_NAME = FALLBACK_MODEL
    print(" BERT tokenizer loaded (fallback).")

# Test tokenization
sample = "Patient presents with chest pain and shortness of breath."
encoded = bert_tokenizer(sample, truncation=True, max_length=64)
print(f"\n Sample tokenization:")
print(f"   Input : {sample}")
print(f"   Tokens: {bert_tokenizer.convert_ids_to_tokens(encoded['input_ids'])}")
print(f"   IDs   : {encoded['input_ids'][:10]}...")

# %% Cell 15
# ============================================================
# CELL 15: BERT-specific Dataset (raw text → tokenized tensors)
# ============================================================

# Increased from 128 → 256: clinical notes average 200-500 words;
# 128 tokens was cutting off most of the diagnostic content.
# Batch reduced from 16 → 8 to compensate for longer sequences.
BERT_MAX_LEN  = 128
BERT_BATCH    = 16


class BERTMedicalDataset(Dataset):
    """Tokenize on-the-fly for BERT fine-tuning."""

    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts     = texts
        self.labels    = torch.tensor(labels, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_len   = max_len

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length      = self.max_len,
            padding         = "max_length",
            truncation      = True,
            return_tensors  = "pt"
        )
        return {
            "input_ids"      : enc["input_ids"].squeeze(0),
            "attention_mask" : enc["attention_mask"].squeeze(0),
            "label"          : self.labels[idx]
        }


bert_train_ds = BERTMedicalDataset(X_raw_train, y_train, bert_tokenizer, BERT_MAX_LEN)
bert_val_ds   = BERTMedicalDataset(X_raw_val,   y_val,   bert_tokenizer, BERT_MAX_LEN)
bert_test_ds  = BERTMedicalDataset(X_raw_test,  y_test,  bert_tokenizer, BERT_MAX_LEN)

bert_train_loader = DataLoader(bert_train_ds, batch_size=BERT_BATCH, shuffle=True)
bert_val_loader   = DataLoader(bert_val_ds,   batch_size=BERT_BATCH, shuffle=False)
bert_test_loader  = DataLoader(bert_test_ds,  batch_size=BERT_BATCH, shuffle=False)

print(f" BERT DataLoaders (MAX_LEN={BERT_MAX_LEN}, BATCH={BERT_BATCH}):")
print(f"   Train : {len(bert_train_loader)} batches × {BERT_BATCH} = ~{len(bert_train_ds)} samples")
print(f"   Val   : {len(bert_val_loader)} batches")
print(f"   Test  : {len(bert_test_loader)} batches")

batch = next(iter(bert_train_loader))
print(f"\n Batch keys: {list(batch.keys())}")
print(f"   input_ids shape      : {batch['input_ids'].shape}")
print(f"   attention_mask shape : {batch['attention_mask'].shape}")

# %% Cell 16
# ============================================================
# CELL 16: Fine-tunable BERT classifier — full fine-tuning
# ============================================================

class BERTMedicalClassifier(nn.Module):
    """
    Fine-tuned BERT/BioBERT for medical specialty classification.

    freeze_layers=0: ALL 12 transformer layers are trained.
    Previously 8 layers were frozen, which severely limited the model.
    Full fine-tuning is standard practice when the pre-training domain
    (biomedical PubMed/PMC) matches the target task.
    """

    def __init__(self, model_name, num_classes, dropout=0.3, freeze_layers=0):
        super().__init__()
        self.bert   = AutoModel.from_pretrained(model_name)
        hidden_size = self.bert.config.hidden_size

        for i, layer in enumerate(self.bert.encoder.layer):
            if i < freeze_layers:
                for param in layer.parameters():
                    param.requires_grad = False

        self.dropout = nn.Dropout(dropout)
        self.fc1     = nn.Linear(hidden_size, 512)
        self.fc2     = nn.Linear(512, num_classes)
        self.relu    = nn.ReLU()
        self.norm    = nn.LayerNorm(512)

    def forward(self, input_ids, attention_mask):
        out     = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_out = out.last_hidden_state[:, 0, :]
        x       = self.dropout(cls_out)
        x       = self.relu(self.norm(self.fc1(x)))
        x       = self.dropout(x)
        return self.fc2(x)


print(f" Loading BERT weights: {BERT_MODEL_NAME} ...")
bert_model = BERTMedicalClassifier(
    model_name    = BERT_MODEL_NAME,
    num_classes   = NUM_CLASSES,
    dropout       = 0.3,
    freeze_layers = 0           # full fine-tuning, all 12 layers
).to(DEVICE)

trainable_bert = sum(p.numel() for p in bert_model.parameters() if p.requires_grad)
total_bert     = sum(p.numel() for p in bert_model.parameters())

print(f" Model loaded!")
print(f"️  'UNEXPECTED key' warnings above are normal — BioBERT's MLM/NSP heads are unused.")
print(f" Total parameters     : {total_bert:,}")
print(f" Trainable parameters : {trainable_bert:,} ({trainable_bert/total_bert*100:.1f}%)")

# %% Cell 17
# ============================================================
# CELL 17: Fine-tune BERT with proper weight-decay grouping
# ============================================================

BERT_EPOCHS  = 10
BERT_LR      = 2e-5
WARMUP_RATIO = 0.1
PATIENCE     = 3

# Standard BERT fine-tuning: don't apply weight decay to bias / LayerNorm
no_decay = ["bias", "LayerNorm.weight"]
grouped_params = [
    {
        "params": [p for n, p in bert_model.named_parameters()
                   if not any(nd in n for nd in no_decay) and p.requires_grad],
        "weight_decay": 0.01,
    },
    {
        "params": [p for n, p in bert_model.named_parameters()
                   if any(nd in n for nd in no_decay) and p.requires_grad],
        "weight_decay": 0.0,
    },
]

total_steps  = len(bert_train_loader) * BERT_EPOCHS
warmup_steps = int(total_steps * WARMUP_RATIO)

bert_optimizer = optim.AdamW(grouped_params, lr=BERT_LR)
bert_scheduler = get_linear_schedule_with_warmup(
    bert_optimizer,
    num_warmup_steps   = warmup_steps,
    num_training_steps = total_steps
)


def bert_train_epoch(model, loader, optimizer, scheduler, criterion):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attn_mask = batch["attention_mask"].to(DEVICE)
        labels    = batch["label"].to(DEVICE)
        optimizer.zero_grad()
        logits = model(input_ids, attn_mask)
        loss   = criterion(logits, labels)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(labels)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += len(labels)
    return total_loss / total, correct / total


def bert_evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(DEVICE)
            attn_mask = batch["attention_mask"].to(DEVICE)
            labels    = batch["label"].to(DEVICE)
            logits = model(input_ids, attn_mask)
            loss   = criterion(logits, labels)
            total_loss += loss.item() * len(labels)
            preds       = logits.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += len(labels)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


bert_history   = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
best_bert_val  = float("inf")
patience_count = 0

print(f" Fine-tuning BERT for up to {BERT_EPOCHS} epochs on {DEVICE}")
print(f"   MAX_LEN={BERT_MAX_LEN} | Batch={BERT_BATCH} | Warmup={warmup_steps}/{total_steps}")
print("=" * 65)
print(f"{'Epoch':>5} | {'Train Loss':>10} | {'Train Acc':>9} | {'Val Loss':>8} | {'Val Acc':>7}")
print("-" * 65)

for epoch in range(1, BERT_EPOCHS + 1):
    tr_loss, tr_acc = bert_train_epoch(
        bert_model, bert_train_loader, bert_optimizer, bert_scheduler, criterion
    )
    vl_loss, vl_acc, _, _ = bert_evaluate(bert_model, bert_val_loader, criterion)

    bert_history["train_loss"].append(tr_loss)
    bert_history["val_loss"].append(vl_loss)
    bert_history["train_acc"].append(tr_acc)
    bert_history["val_acc"].append(vl_acc)

    marker = " " if vl_loss < best_bert_val else ""
    print(f"{epoch:>5} | {tr_loss:>10.4f} | {tr_acc:>9.4f} | {vl_loss:>8.4f} | {vl_acc:>7.4f}{marker}")

    if vl_loss < best_bert_val:
        best_bert_val  = vl_loss
        torch.save(bert_model.state_dict(), "best_bert_model.pt")
        patience_count = 0
    else:
        patience_count += 1
        if patience_count >= PATIENCE:
            print(f"\n️  Early stopping at epoch {epoch} (patience={PATIENCE})")
            break

print("=" * 65)
bert_model.load_state_dict(torch.load("best_bert_model.pt", map_location=DEVICE))
print(" Best BERT model loaded.")
plot_training_curves(bert_history, "Fine-tuned BERT")

# %% Cell 18
import pickle
torch.save(bert_model.state_dict(), "/kaggle/working/best_bert_model.pt")
torch.save(lstm_model.state_dict(), "/kaggle/working/best_lstm_model.pt")
with open("/kaggle/working/class_names.pkl", "wb") as f:
    pickle.dump(CLASS_NAMES, f)
print("Models saved to /kaggle/working/")

# %% Cell 19
# ============================================================
# CELL 18: Full evaluation of fine-tuned BERT
# ============================================================

_, bert_test_acc, bert_preds, bert_true = bert_evaluate(
    bert_model, bert_test_loader, criterion
)

print("━" * 60)
print(f"   BERT Test Accuracy: {bert_test_acc:.4f} ({bert_test_acc*100:.2f}%)")
print("━" * 60)

bert_f1 = f1_score(bert_true, bert_preds, average="weighted")
print(f"   Weighted F1: {bert_f1:.4f}")

print("\n Classification Report:")
print(classification_report(
    bert_true, bert_preds,
    target_names=CLASS_NAMES,
    digits=4
))

# Confusion matrix
cm_bert = confusion_matrix(bert_true, bert_preds)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm_bert, annot=True, fmt="d", cmap="Greens",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
ax.set_title("Fine-tuned BERT — Confusion Matrix (Test Set)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("bert_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# %% Cell 20
# ============================================================
# CELL 19: Comprehensive model comparison
# ============================================================

from sklearn.metrics import precision_score, recall_score

def per_class_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average=None)


# Aggregate metrics
metrics = {
    "BiLSTM": {
        "accuracy" : lstm_test_acc,
        "f1_macro" : f1_score(lstm_true, lstm_preds, average="macro"),
        "f1_weighted": f1_score(lstm_true, lstm_preds, average="weighted"),
        "precision" : precision_score(lstm_true, lstm_preds, average="weighted"),
        "recall"    : recall_score(lstm_true, lstm_preds, average="weighted"),
        "per_class_f1": per_class_f1(lstm_true, lstm_preds),
    },
    "BERT": {
        "accuracy" : bert_test_acc,
        "f1_macro" : f1_score(bert_true, bert_preds, average="macro"),
        "f1_weighted": f1_score(bert_true, bert_preds, average="weighted"),
        "precision" : precision_score(bert_true, bert_preds, average="weighted"),
        "recall"    : recall_score(bert_true, bert_preds, average="weighted"),
        "per_class_f1": per_class_f1(bert_true, bert_preds),
    },
}

# ---- Summary table ----
summary_df = pd.DataFrame({
    "Model"     : ["BiLSTM", "Fine-tuned BERT"],
    "Accuracy"  : [metrics["BiLSTM"]["accuracy"],   metrics["BERT"]["accuracy"]],
    "F1 (Macro)": [metrics["BiLSTM"]["f1_macro"],   metrics["BERT"]["f1_macro"]],
    "F1 (Weighted)": [metrics["BiLSTM"]["f1_weighted"], metrics["BERT"]["f1_weighted"]],
    "Precision" : [metrics["BiLSTM"]["precision"],  metrics["BERT"]["precision"]],
    "Recall"    : [metrics["BiLSTM"]["recall"],      metrics["BERT"]["recall"]],
})
summary_df = summary_df.set_index("Model").round(4)

print(" Model Comparison Summary:")
print(summary_df.to_string())

# ---- Bar chart comparison ----
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

# Overall metrics
metric_names = ["Accuracy", "F1 (Macro)", "F1 (Weighted)", "Precision", "Recall"]
lstm_vals = summary_df.loc["BiLSTM"].values
bert_vals = summary_df.loc["Fine-tuned BERT"].values

x = np.arange(len(metric_names))
w = 0.35

axes[0].bar(x - w/2, lstm_vals, w, label="BiLSTM",      color="steelblue",  alpha=0.85)
axes[0].bar(x + w/2, bert_vals, w, label="Fine-tuned BERT", color="tomato", alpha=0.85)
axes[0].set_xticks(x)
axes[0].set_xticklabels(metric_names, rotation=20)
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("Score")
axes[0].set_title("Overall Performance Comparison", fontweight="bold")
axes[0].legend()

for bar_group in [axes[0].patches[:5], axes[0].patches[5:]]:
    for bar in bar_group:
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., h + 0.01,
                     f"{h:.3f}", ha="center", va="bottom", fontsize=8)

# Per-class F1
lstm_pcf1 = metrics["BiLSTM"]["per_class_f1"]
bert_pcf1 = metrics["BERT"]["per_class_f1"]

xc = np.arange(len(CLASS_NAMES))
axes[1].bar(xc - w/2, lstm_pcf1, w, label="BiLSTM",       color="steelblue",  alpha=0.85)
axes[1].bar(xc + w/2, bert_pcf1, w, label="Fine-tuned BERT", color="tomato",  alpha=0.85)
axes[1].set_xticks(xc)
axes[1].set_xticklabels(CLASS_NAMES, rotation=45, ha="right")
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("F1 Score")
axes[1].set_title("Per-Class F1 Score Comparison", fontweight="bold")
axes[1].legend()

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=150, bbox_inches="tight")
plt.show()

