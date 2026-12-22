# FairSight

**🏆 First place · AI Nexus Hackathon · April 2026**

Our team built FairSight to help writers spot and revise potentially biased language. A sentence like “Women always exaggerate their pain” combines a group reference, an absolute claim and a dismissive verb. FairSight surfaces those phrases so a reviewer can examine the claim in context.

## Hackathon code

The [hackathon folder](hackathon/) preserves two original files from our project.

- [Python service](hackathon/bias_service.py) — A FastAPI service with a DeBERTa v3 classifier, attention pooling, sentence analysis and label-specific revision suggestions.
- [Node.js client](hackathon/biasClient.js) — An Axios client for single passages, batch requests and quick score lookups.

The original service requires the trained FairSight checkpoint and tokenizer. Those artifacts are unavailable in this repository. The archived service expects a trusted local checkpoint. For the local demo, use the files at the repository root.

## Portfolio demo

The runnable version at the repository root was added after the hackathon. It includes a local web interface, an updated Node client and integration tests. The preview highlights English phrases with rules and asks review questions. It produces no AI predictions or accuracy claims.

### Run the demo

Use Python 3.10+ and, for the command-line client and tests, Node.js 20+. From the repository root, create a virtual environment with `python -m venv .venv`. Activate it using the command for your shell.

| Shell | Command |
| --- | --- |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| macOS or Linux | `source .venv/bin/activate` |

Then start the server.

```sh
python -m pip install -r requirements.txt
python -m uvicorn bias_service:app --host 127.0.0.1 --port 8000
```

Open [the local demo](http://127.0.0.1:8000/) or [the API explorer](http://127.0.0.1:8000/docs). The page needs the running Python server. Use fictional or de-identified text. This is a local prototype without authentication.

Try three passages to see both the usefulness and limits of phrase matching.

| Passage | Expected preview | What to discuss |
| --- | --- | --- |
| Women always exaggerate their pain. | Women, always, exaggerate | Group reference, absolute claim and potentially dismissive verb |
| The team recorded the patient’s description of pain. | No matches | A specific observation replaces a generalisation |
| Women participated in the study. | Women | A neutral mention also matches. Context matters. |

In a second terminal, try the Node client. It uses built-in fetch and needs no npm install.

```sh
node biasClient.js "Women always exaggerate their pain."
```

## API behaviour

| Route | Example body | Result |
| --- | --- | --- |
| GET /health | — | Check `model_ready` before requesting predictions |
| POST /preview | `{"text":"Everyone agreed."}` | Phrase, category and Unicode offsets within trimmed text. No verdict. |
| POST /bias | `{"text":"Example.","include_sentences":false}` | Model analysis, or HTTP 503 when unavailable |
| POST /bias/batch | `{"texts":["First.","Second."]}` | Results in input order, or HTTP 503 when unavailable |

The client exports `previewPhrases`, `checkBias`, `checkBiasBatch` and `getBiasScore`. Set `BIAS_API_URL` to change the base URL. A client return value of `null` indicates failure. Never treat it as a clean result.

Blank passages, texts over 4,000 characters and batches outside 1–16 items return HTTP 422. Model inputs are limited to 256 tokens including special tokens. Longer passages must be split explicitly. Sentence analysis uses a punctuation heuristic and allows 32 segments. Pass `include_sentences: false` to skip that work.

## Tests

```sh
python -m unittest -v
```

Five tests start a temporary local API and exercise the real Node client. They cover preview mode, missing weights, validation, score calculation, quick mode and batch ordering. Fixed test values stand in for model outputs only inside the tests. The tests do not measure accuracy.

## Model integration reference

1. Obtain a trusted FairSight export matching the training architecture. A base DeBERTa model alone lacks the trained classification head.
2. Place `fairsight_deberta_v3.pt` and the tokenizer files saved with `save_pretrained` in `fairsight_model/` beside the service, or set `FAIRSIGHT_MODEL_DIR`. Include the matching encoder `config.json` for offline startup. Otherwise the service resolves the configuration using the checkpoint’s `model_name`.
3. Install the optional packages listed in the comments in `requirements.txt`. The checkpoint must be loadable with `weights_only=True` and contain `model_state`, `num_labels`, `model_name` and a numeric `threshold`. Check all nine labels against `ALL_LABELS` in training order.
4. Restart the service. Confirm `model_ready` is true, then exercise both prediction routes on labelled examples. The web page always shows the rule-based preview.

The model path computes a weighted mean across eight bias probabilities. The ninth label, `no_bias`, carries zero weight. The overall score is an index, not a probability of bias. For example, a gender-bias probability of 0.99 with all other signals zero yields 14/100. At a 0.5 threshold, `is_biased` would still be true. Review individual labels alongside the score.

Review highlighted language in context. A match alone cannot establish bias, and an unmatched passage may still contain a stereotype.
