import { pipeline, RawImage }
  from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/dist/transformers.min.js';

let textPipe   = null;
let visionPipe = null;

self.onmessage = async ({ data }) => {
  const { id, type, payload } = data;
  try {
    let result;

    if (type === 'init') {
      await ensureText();
      result = { ready: true };

    } else if (type === 'init-vision') {
      await ensureVision();
      result = { ready: true };

    } else if (type === 'embed-text') {
      // payload.texts: string[]  — caller must add 'search_document:' or 'search_query:' prefix
      result = await embedTexts(payload.texts);

    } else if (type === 'embed-image') {
      // payload.dataUrl: string
      result = await embedImage(payload.dataUrl);
    }

    self.postMessage({ id, result });
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};

// ── Text: nomic-embed-text-v1.5 (768d) ──────────────────────────────────────
async function ensureText() {
  if (textPipe) return;
  progress('Downloading nomic-embed-text…', 0);
  textPipe = await pipeline(
    'feature-extraction',
    'nomic-ai/nomic-embed-text-v1.5',
    {
      quantized: true,
      progress_callback: ({ progress }) =>
        progress != null && self.postMessage({ type: 'progress', message: 'nomic-text loading…', value: Math.round(progress) }),
    }
  );
  progress('Text embeddings ready — 768d', 100);
}

async function embedTexts(texts) {
  await ensureText();
  const out = [];
  for (const t of texts) {
    const res = await textPipe(t.slice(0, 2048), { pooling: 'mean', normalize: true });
    out.push(Array.from(res.data));
  }
  return out;
}

// ── Vision: nomic-embed-vision-v1.5 (768d — same space as text) ─────────────
async function ensureVision() {
  if (visionPipe) return;
  progress('Downloading nomic-embed-vision…', 0);
  visionPipe = await pipeline(
    'image-feature-extraction',
    'nomic-ai/nomic-embed-vision-v1.5',
    {
      quantized: true,
      progress_callback: ({ progress }) =>
        progress != null && self.postMessage({ type: 'progress', message: 'nomic-vision loading…', value: Math.round(progress) }),
    }
  );
  progress('Vision embeddings ready — 768d', 100);
}

async function embedImage(dataUrl) {
  await ensureVision();
  const img = await RawImage.fromURL(dataUrl);
  const res = await visionPipe(img, { pooling: 'mean', normalize: true });
  return Array.from(res.data);
}

function progress(message, value) {
  self.postMessage({ type: 'progress', message, value });
}
