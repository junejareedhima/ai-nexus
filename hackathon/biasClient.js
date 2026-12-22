// biasClient.js
// Drop this into your Node/Express backend.
// Usage: const { checkBias, checkBiasBatch } = require("./biasClient");

const axios = require("axios");

const BIAS_API_URL = process.env.BIAS_API_URL || "http://127.0.0.1:8000";

/**
 * Analyse a single text string for bias.
 *
 * Returns an object with:
 *   - score          {number}  0–100  (main field — 0 = clean, 100 = maximally biased)
 *   - is_biased      {boolean}
 *   - primary_bias   {string|null}  e.g. "gender_bias", "racial_bias", ...
 *   - justification  {string}  plain-English explanation
 *   - fixes          {Array}   [{label, suggestion}]
 *   - triggers       {Array}   matched linguistic patterns
 *   - label_scores   {Array}   full per-label breakdown
 *   - sentences      {Array}   sentence-level scores (omitted if includeSentences=false)
 *   - latency_ms     {number}
 *
 * Returns null on any error (logs the error internally).
 *
 * @param {string}  text
 * @param {boolean} includeSentences  pass false to skip per-sentence analysis (faster)
 */
async function checkBias(text, includeSentences = true) {
  try {
    const res = await axios.post(`${BIAS_API_URL}/bias`, {
      text,
      include_sentences: includeSentences,
    });
    return res.data;
  } catch (err) {
    console.error("Bias API error:", err.message);
    return null;
  }
}

/**
 * Analyse multiple texts in one round-trip.
 *
 * @param {string[]} texts
 * @returns {Array|null}  array of result objects (same order as input), or null on error
 */
async function checkBiasBatch(texts) {
  try {
    const res = await axios.post(`${BIAS_API_URL}/bias/batch`, { texts });
    return res.data;
  } catch (err) {
    console.error("Bias batch API error:", err.message);
    return null;
  }
}

/**
 * Convenience helper — returns just the score and a one-line verdict.
 * Useful when you only need a quick gate (e.g. block if score > 50).
 *
 * @param {string} text
 * @returns {{ score: number, is_biased: boolean, primary_bias: string|null, justification: string } | null}
 */
async function getBiasScore(text) {
  const result = await checkBias(text, false); // skip sentences for speed
  if (!result) return null;
  return {
    score:        result.score,
    is_biased:    result.is_biased,
    primary_bias: result.primary_bias,
    justification: result.justification,
  };
}

module.exports = { checkBias, checkBiasBatch, getBiasScore };


// ─── USAGE EXAMPLES (remove in production) ───────────────────────────────────
if (require.main === module) {
  (async () => {
    // 1. Full analysis
    const full = await checkBias(
      "Women always dramatically over-report pain levels."
    );
    console.log("Score:", full.score, "| Biased:", full.is_biased);
    console.log("Primary bias:", full.primary_bias);
    console.log("Justification:", full.justification);
    console.log("Fixes:", full.fixes);

    // 2. Quick score gate
    const quick = await getBiasScore("The patient was assessed using validated pain scales.");
    console.log("\nQuick check:", quick);

    // 3. Batch
    const batch = await checkBiasBatch([
      "Elderly patients are too confused to follow treatment plans.",
      "Blood pressure should be measured after five minutes of rest.",
    ]);
    batch.forEach((r) =>
      console.log(`\n[${r.score}/100] ${r.primary_bias || "clean"} — ${r.text.slice(0, 60)}`)
    );
  })();
}
