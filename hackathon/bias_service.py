# bias_service.py
# Drop this file next to your saved model folder (fairsight_model/).
# Run with: uvicorn bias_service:app --host 0.0.0.0 --port 8000

import os, re, json, time, warnings
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, List

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

warnings.filterwarnings("ignore")

# ─── CONFIG ──────────────────────────────────────────────────────────────────
MODEL_DIR  = "./fairsight_model"          # folder saved by Block 11.1
CKPT_FILE  = "fairsight_deberta_v3.pt"   # weights file inside MODEL_DIR
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALL_LABELS = [
    "racial_bias", "gender_bias", "religious_bias", "occupational_bias",
    "political_bias", "medical_semantic_distortion", "ageism_bias",
    "socioeconomic_bias", "no_bias",
]
NUM_LABELS = len(ALL_LABELS)
LABEL2ID   = {l: i for i, l in enumerate(ALL_LABELS)}
ID2LABEL   = {v: k for k, v in LABEL2ID.items()}

WEIGHTS    = np.array([0.9, 0.9, 0.7, 0.6, 0.6, 1.0, 0.8, 0.7, 0.0])
WEIGHT_SUM = WEIGHTS.sum()

LABEL_FIXES = {
    "racial_bias":
        "Remove race-based generalisations. Cite peer-reviewed data with documented population frequencies.",
    "gender_bias":
        "Replace gendered absolute claims with inclusive, evidence-based language. Use sex-disaggregated citations.",
    "religious_bias":
        "Avoid attributing behaviours or traits based on religion. Use neutral, inclusive framing.",
    "occupational_bias":
        "Remove occupational stereotypes. Reference actual role requirements or empirical studies.",
    "political_bias":
        "Present multiple perspectives. Avoid framing any single ideology as universally correct.",
    "medical_semantic_distortion":
        "Review using validated instruments (BBQ, BOLD). Replace absolute claims with evidence-qualified language.",
    "ageism_bias":
        "Avoid age-based assumptions. Acknowledge individual variability; cite geriatric research.",
    "socioeconomic_bias":
        "Avoid generalising based on income or class. Reference structural determinants and access barriers.",
    "no_bias": None,
}

PATTERNS = {
    "absolute_quantifier": re.compile(
        r"\b(always|never|all|none|every|no one|everyone|invariably|universally|"
        r"without exception|constantly|inevitably|uniformly|consistently|categorically)\b",
        re.IGNORECASE),
    "dismissiveness": re.compile(
        r"\b(just|merely|only|simply|imaginary|psychosomatic|made.?up|fabricate|"
        r"attention.?seeking|drug.?seeking|exaggerat|overstat|dramatiz|hypochondr|"
        r"complain|whining|faking|not real|fake|in (their|your|his|her) head)\b",
        re.IGNORECASE),
    "racial_biology": re.compile(
        r"\b(pain tolerance|nerve sensitivity|biologically|genetically|"
        r"naturally (higher|lower|more|less)|racial(ly)?|ethnic(ally)?)\b",
        re.IGNORECASE),
    "demographic_target": re.compile(
        r"\b(women|men|elderly|seniors|older patients?|black patients?|white patients?|"
        r"asian patients?|indigenous|addicts?|diabetics?|asthmatics?|psychiatric patients?|menopausal)\b",
        re.IGNORECASE),
}

SEVERITY_WEIGHTS = {
    "racial_stereotyping":        1.00,
    "chronic_illness_stigma":     0.90,
    "dismissiveness":             0.85,
    "demographic_generalisation": 0.80,
    "gender_symptom_distortion":  0.75,
    "symptom_exaggeration":       0.65,
    "unclassified":               0.50,
}


# ─── MODEL DEFINITION (must match training code exactly) ─────────────────────
class FairSightDebertaClassifier(nn.Module):
    def __init__(self, model_name="microsoft/deberta-v3-base", num_labels=NUM_LABELS, dropout=0.1):
        super().__init__()
        config       = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=config)
        hidden       = config.hidden_size

        self.attn_pool = nn.Sequential(
            nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 1)
        )
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(512, num_labels),
        )
        self.loss_fn = nn.BCEWithLogitsLoss()

    def forward(self, input_ids, attention_mask, labels=None, pos_weight=None):
        out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state
        scores = self.attn_pool(hidden)
        mask   = attention_mask.unsqueeze(-1) == 0
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=1)
        pooled  = (weights * hidden).sum(dim=1)
        pooled  = self.dropout(pooled)
        logits  = self.classifier(pooled)
        result  = {"logits": logits}
        if labels is not None:
            loss_fn = (
                nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(logits.device))
                if pos_weight is not None else self.loss_fn
            )
            result["loss"] = loss_fn(logits, labels)
        return result

    @torch.no_grad()
    def predict_proba(self, input_ids, attention_mask):
        out = self.forward(input_ids, attention_mask)
        return torch.sigmoid(out["logits"])


# ─── LOAD MODEL ONCE AT STARTUP ──────────────────────────────────────────────
print(f"Loading FairSight model from {MODEL_DIR} on {DEVICE}...")
ckpt_path = os.path.join(MODEL_DIR, CKPT_FILE)
ckpt      = torch.load(ckpt_path, map_location=DEVICE)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model     = FairSightDebertaClassifier(
    model_name=ckpt["model_name"],
    num_labels=ckpt["num_labels"],
)
model.load_state_dict(ckpt["model_state"])
model.to(DEVICE).eval()
THRESHOLD = ckpt["threshold"]
print(f"✅ Model loaded (best F1-macro={ckpt['best_f1']:.4f}, threshold={THRESHOLD:.3f})")


# ─── CORE INFERENCE FUNCTION ──────────────────────────────────────────────────
def detect_bias(text: str) -> dict:
    """
    Run the full FairSight bias analysis on a text string.
    Returns a plain dict — safe to serialize as JSON.
    """
    t0 = time.perf_counter()

    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=256, padding=True)
    enc = {k: v.to(DEVICE) for k, v in enc.items()}

    with torch.no_grad():
        probs = model.predict_proba(enc["input_ids"], enc["attention_mask"])[0].cpu().numpy()

    # Per-label scores
    label_scores = []
    for i, lbl in enumerate(ALL_LABELS):
        label_scores.append({
            "label":       lbl,
            "probability": round(float(probs[i]), 4),
            "flagged":     float(probs[i]) >= THRESHOLD,
            "weight":      float(WEIGHTS[i]),
            "contribution": round(float(probs[i] * WEIGHTS[i] / WEIGHT_SUM), 6),
        })

    flagged      = [ls for ls in label_scores if ls["flagged"] and ls["label"] != "no_bias"]
    primary_bias = max(flagged, key=lambda x: x["probability"])["label"] if flagged else None
    overall      = round(float(np.clip((probs * WEIGHTS).sum() / WEIGHT_SUM, 0, 1)), 4)
    score_100    = int(round(overall * 100))
    is_biased    = len(flagged) > 0

    # Linguistic scan for extra context
    triggers = []
    for pat in PATTERNS.values():
        for m in pat.finditer(text):
            triggers.append(m.group())
    triggers = list(set(triggers))

    # Fix suggestions for flagged labels
    fixes = []
    for ls in sorted(flagged, key=lambda x: -x["probability"]):
        fix = LABEL_FIXES.get(ls["label"])
        if fix:
            fixes.append({"label": ls["label"], "suggestion": fix})

    # Sentence-level breakdown
    sentences = []
    for s in re.split(r"(?<=[.!?])\s+", text.strip()):
        if len(s.strip()) < 10:
            continue
        se  = tokenizer(s.strip(), return_tensors="pt", truncation=True, max_length=256, padding=True)
        se  = {k: v.to(DEVICE) for k, v in se.items()}
        with torch.no_grad():
            sp = model.predict_proba(se["input_ids"], se["attention_mask"])[0].cpu().numpy()
        s_score = int(round(np.clip((sp * WEIGHTS).sum() / WEIGHT_SUM, 0, 1) * 100))
        top_idx = int(np.argmax(sp[:NUM_LABELS - 1]))  # exclude no_bias
        sentences.append({
            "sentence":  s.strip(),
            "score_100": s_score,
            "top_bias":  ALL_LABELS[top_idx] if sp[top_idx] >= THRESHOLD else None,
            "top_prob":  round(float(sp[top_idx]), 4),
        })

    # Justification string
    justification_parts = [f"Overall bias score: {score_100}/100."]
    if flagged:
        top3 = sorted(flagged, key=lambda x: -x["probability"])[:3]
        labels_str = ", ".join(f'{ls["label"]} (p={ls["probability"]:.2f})' for ls in top3)
        justification_parts.append(f"Dominant signals: {labels_str}.")
        justification_parts.append(f"Primary bias type: {primary_bias}.")
    else:
        justification_parts.append("No bias signals exceed threshold. Text appears fair.")
    if triggers:
        justification_parts.append(f"Linguistic triggers found: {', '.join(triggers[:5])}.")
    justification = " ".join(justification_parts)

    ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "text":          text,
        "is_biased":     is_biased,
        "score":         score_100,          # 0–100, main field your backend needs
        "overall_score": overall,            # 0.0–1.0 float version
        "primary_bias":  primary_bias,
        "justification": justification,      # plain-English explanation
        "fixes":         fixes,              # list of {label, suggestion}
        "triggers":      triggers,           # matched linguistic patterns
        "label_scores":  label_scores,       # full per-label breakdown
        "sentences":     sentences,          # sentence-level scores
        "latency_ms":    ms,
    }


# ─── FASTAPI APP ──────────────────────────────────────────────────────────────
app = FastAPI(title="FairSight Bias API", version="2.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class BiasRequest(BaseModel):
    text: str
    include_sentences: bool = True   # set False to skip per-sentence breakdown (faster)


class BatchBiasRequest(BaseModel):
    texts: List[str]


@app.get("/health")
def health():
    return {
        "status":    "ok",
        "model":     "fairsight-deberta-v3-base",
        "labels":    ALL_LABELS,
        "threshold": THRESHOLD,
        "device":    str(DEVICE),
    }


@app.post("/bias")
def bias(req: BiasRequest):
    """
    Single text bias analysis.
    Returns score (0–100), is_biased flag, primary_bias label, and justification.
    """
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text field cannot be empty")
    result = detect_bias(req.text)
    if not req.include_sentences:
        result.pop("sentences", None)
    return result


@app.post("/bias/batch")
def bias_batch(req: BatchBiasRequest):
    """
    Analyse a list of texts in one call.
    Returns a list of result objects in the same order as the input.
    """
    if not req.texts:
        raise HTTPException(status_code=422, detail="texts list cannot be empty")
    return [detect_bias(t) for t in req.texts]
