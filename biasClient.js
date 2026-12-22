// CommonJS for Node 20+. No npm dependencies.
const base = (process.env.BIAS_API_URL || "http://127.0.0.1:8000").replace(/\/+$/, "");

async function request(path, body) {
  try {
    const response = await fetch(base + path, {
      method: body ? "POST" : "GET",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(30000),
      redirect: "error",
    });
    if (!response.ok) {
      // Avoid logging the input text, including validation error payloads.
      throw new Error("HTTP " + response.status);
    }
    return await response.json();
  } catch (error) {
    console.error("FairSight " + path + ": " + error.message);
    return null;
  }
}

// null means the request failed. It never means "no bias".
function checkBias(text, includeSentences = true) {
  return request("/bias", { text, include_sentences: includeSentences });
}

function checkBiasBatch(texts, includeSentences = true) {
  return request("/bias/batch", { texts, include_sentences: includeSentences });
}

async function getBiasScore(text) {
  const result = await checkBias(text, false);
  if (!result) return null;
  const { score, is_biased, primary_bias, justification } = result;
  return { score, is_biased, primary_bias, justification };
}

function previewPhrases(text) {
  return request("/preview", { text });
}

module.exports = { checkBias, checkBiasBatch, getBiasScore, previewPhrases };

async function main() {
  const health = await request("/health");
  if (!health) throw new Error("Start the FairSight service first.");
  const sample = process.argv.slice(2).join(" ") || "Women always exaggerate their pain.";
  if (!health.model_ready) {
    console.log("Phrase preview only. No model or bias score available.");
    const preview = await previewPhrases(sample);
    if (!preview) throw new Error("Preview failed.");
    console.table(preview.matches);
    return;
  }
  const result = await checkBias(sample);
  if (!result) throw new Error("Analysis failed.");
  console.log(result);
}

if (require.main === module) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
