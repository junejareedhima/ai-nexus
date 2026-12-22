"""FairSight inference service. Start with python -m uvicorn bias_service:app."""
import os
import re
import time
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints

MODEL_DIR = Path(os.environ.get("FAIRSIGHT_MODEL_DIR", Path(__file__).parent / "fairsight_model"))
CKPT_FILE = "fairsight_deberta_v3.pt"
MAX_TOKENS = 256
MAX_SENTENCES = 32
ALL_LABELS = [
    "racial_bias", "gender_bias", "religious_bias", "occupational_bias",
    "political_bias", "medical_semantic_distortion", "ageism_bias",
    "socioeconomic_bias", "no_bias",
]
NUM_LABELS = len(ALL_LABELS)

WEIGHTS = (0.9, 0.9, 0.7, 0.6, 0.6, 1.0, 0.8, 0.7, 0.0)
WEIGHT_SUM = sum(WEIGHTS)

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
        "Check the original source for changes in meaning, scope or certainty.",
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
        r"\b(just|merely|only|simply|imaginary|psychosomatic|made[- ]?up|fabricate|"
        r"attention.?seeking|drug.?seeking|exaggerat\w*|overstat\w*|dramati[sz]\w*|hypochondr\w*|"
        r"complain\w*|whining|faking|not real|fake|in (their|your|his|her) head)\b",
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


def load_model(folder):
    """Keep the original architecture and state dict names, loading once per worker."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    class FairSightDebertaClassifier(nn.Module):
        def __init__(self, model_name="microsoft/deberta-v3-base", num_labels=NUM_LABELS, dropout=0.1):
            super().__init__()
            config       = AutoConfig.from_pretrained(model_name)
            self.encoder = AutoModel.from_config(config)
            hidden       = config.hidden_size

            self.attn_pool = nn.Sequential(
                nn.Linear(hidden, 128), nn.Tanh(), nn.Linear(128, 1)
            )
            self.dropout    = nn.Dropout(dropout)
            self.classifier = nn.Sequential(
                nn.Linear(hidden, 512), nn.LayerNorm(512), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(512, num_labels),
            )

        def forward(self, input_ids, attention_mask):
            out    = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state
            scores = self.attn_pool(hidden)
            mask   = attention_mask.unsqueeze(-1) == 0
            scores = scores.masked_fill(mask, float("-inf"))
            weights = torch.softmax(scores, dim=1)
            pooled  = (weights * hidden).sum(dim=1)
            pooled  = self.dropout(pooled)
            logits  = self.classifier(pooled)
            return torch.sigmoid(logits)

    ckpt = torch.load(folder / CKPT_FILE, map_location="cpu", weights_only=True)
    if ckpt["num_labels"] != NUM_LABELS or list(ckpt.get("labels", ALL_LABELS)) != ALL_LABELS:
        raise ValueError("Checkpoint labels must match ALL_LABELS in training order.")
    threshold = float(ckpt["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("Expected a threshold between 0 and 1.")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    config_path = folder if (folder / "config.json").exists() else ckpt["model_name"]
    model = FairSightDebertaClassifier(config_path)
    model.load_state_dict(ckpt["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    lock = Lock()

    @torch.inference_mode()
    def predict(text):
        with lock:
            enc = tokenizer(text, return_tensors="pt", truncation=False)
            if enc["input_ids"].shape[1] > MAX_TOKENS:
                raise HTTPException(422, "Text exceeds 256 tokens. Split it into shorter passages.")
            return model(enc["input_ids"].to(device), enc["attention_mask"].to(device))[0].tolist()

    return predict, threshold, str(device)


@asynccontextmanager
async def lifespan(app):
    app.state.engine = None
    if (MODEL_DIR / CKPT_FILE).is_file():
        app.state.engine = load_model(MODEL_DIR)
    yield
    app.state.engine = None


app = FastAPI(title="FairSight Bias API", version="2.1.0", lifespan=lifespan)
Passage = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]


class BiasRequest(BaseModel):
    text: Passage
    include_sentences: bool = True


class BatchBiasRequest(BaseModel):
    texts: list[Passage] = Field(min_length=1, max_length=16)
    include_sentences: bool = True


def matches(text):
    hits = [{"phrase": m.group(), "category": category, "start": m.start(), "end": m.end()}
            for category, pattern in PATTERNS.items() for m in pattern.finditer(text)]
    return sorted(hits, key=lambda item: item["start"])


def aggregate(probs):
    return round(sum(p * w for p, w in zip(probs, WEIGHTS)) / WEIGHT_SUM, 4)


def detect_bias(text, engine, include_sentences=True):
    start = time.perf_counter()
    predict, threshold, _ = engine
    parts = re.split(r"(?<=[.!?])\s+", text) if include_sentences else []
    if len(parts) > MAX_SENTENCES:
        raise HTTPException(422, "Too many sentences. Split the text or disable sentence analysis.")
    probs = predict(text)
    labels = [
        {"label": label, "probability": round(p, 4), "flagged": p >= threshold,
         "weight": w, "contribution": round(p * w / WEIGHT_SUM, 6)}
        for label, p, w in zip(ALL_LABELS, probs, WEIGHTS, strict=True)
    ]
    flagged = sorted((i for i in range(NUM_LABELS - 1) if probs[i] >= threshold),
                     key=lambda i: -probs[i])
    overall = aggregate(probs)
    explanation = (", ".join(f"{ALL_LABELS[i]} ({probs[i]:.2f})" for i in flagged[:3])
                   or "No bias label reached the threshold.")
    result = {
        "text": text, "is_biased": bool(flagged), "score": round(overall * 100),
        "overall_score": overall, "primary_bias": ALL_LABELS[flagged[0]] if flagged else None,
        "justification": f"Model signals at threshold {threshold:.3f}: {explanation}",
        "fixes": [{"label": ALL_LABELS[i], "suggestion": LABEL_FIXES[ALL_LABELS[i]]}
                  for i in flagged],
        "triggers": list(dict.fromkeys(hit["phrase"] for hit in matches(text))),
        "label_scores": labels,
    }
    if include_sentences:
        result["sentences"] = []
        for sentence in parts:
            sp = probs if sentence == text else predict(sentence)
            top = max(range(NUM_LABELS - 1), key=sp.__getitem__)
            result["sentences"].append({
                "sentence": sentence, "score_100": round(aggregate(sp) * 100),
                "top_bias": ALL_LABELS[top] if sp[top] >= threshold else None,
                "top_prob": round(sp[top], 4),
            })
    result["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return result


def require_engine():
    if app.state.engine is None:
        raise HTTPException(503, "FairSight model unavailable. Use /preview for phrase matches only.")
    return app.state.engine


@app.get("/health")
def health():
    engine = app.state.engine
    return {"status": "ok" if engine else "preview_only", "model_ready": bool(engine),
            "model": "fairsight-deberta-v3-base" if engine else None, "labels": ALL_LABELS,
            "threshold": engine[1] if engine else None, "device": engine[2] if engine else None}


@app.post("/preview")
def preview(req: BiasRequest):
    """Match phrases with regular expressions. This route never runs the classifier."""
    return {"mode": "rules_only", "text": req.text, "matches": matches(req.text)}


@app.post("/bias")
def bias(req: BiasRequest):
    return detect_bias(req.text, require_engine(), req.include_sentences)


@app.post("/bias/batch")
def bias_batch(req: BatchBiasRequest):
    engine = require_engine()
    return [detect_bias(text, engine, req.include_sentences) for text in req.texts]


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(Path(__file__).with_name("index.html"))
