// Model priority: Gemma 3n → Gemma 2 2B → Phi-3.5 mini
const MODEL_PRIORITY = [
  'gemma-3n-E2B-it-q4f16_1-MLC',
  'gemma-2-2b-it-q4f16_1-MLC',
  'Phi-3.5-mini-instruct-q4f16_1-MLC',
];

let engine     = null;
let engineType = 'none'; // 'webllm' | 'none'

self.onmessage = async ({ data }) => {
  const { id, type, payload } = data;
  try {
    if (type === 'init') {
      await initEngine();
      self.postMessage({ id, result: { ready: true, engineType } });

    } else if (type === 'generate') {
      await generate(id, payload.question, payload.chunks);
    }
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};

async function initEngine() {
  let webllm;
  try {
    webllm = await import('https://esm.run/@mlc-ai/web-llm');
  } catch {
    engineType = 'none';
    progress('WebLLM unavailable — retrieval-only mode', 100);
    return;
  }

  // Find which models are available in the registry
  const available = new Set(
    (webllm.prebuiltAppConfig?.model_list ?? []).map(m => m.model_id)
  );

  const modelId = MODEL_PRIORITY.find(m => available.has(m)) ?? MODEL_PRIORITY[1];

  try {
    progress(`Loading ${modelId} (first load ~2 GB)…`, 0);
    engine = await webllm.CreateMLCEngine(modelId, {
      initProgressCallback: ({ progress: p, text }) =>
        self.postMessage({ type: 'progress', message: text ?? 'Loading LLM…', value: Math.round((p ?? 0) * 100) }),
    });
    engineType = 'webllm';
    progress(`${modelId} ready`, 100);
  } catch (err) {
    engineType = 'none';
    progress(`LLM load failed (${err.message}) — retrieval mode`, 100);
  }
}

async function generate(id, question, chunks) {
  if (engineType === 'none' || !engine) {
    self.postMessage({ id, type: 'token', token: formatFallback(question, chunks) });
    self.postMessage({ id, type: 'done' });
    return;
  }

  const ctx = chunks
    .map((c, i) => {
      const label = `[${i + 1}] ${c.file_name ?? 'doc'} — page ${c.page ?? '?'}`;
      return c.type === 'image'
        ? `${label}\n[This chunk is an image; described visually]`
        : `${label}\n${c.content}`;
    })
    .join('\n\n');

  const messages = [
    {
      role: 'system',
      content:
        'You are a precise document assistant. Answer using ONLY the provided excerpts. ' +
        'Cite which excerpt number supports your answer. If the answer is not in the excerpts, say so.',
    },
    {
      role: 'user',
      content: `Excerpts:\n\n${ctx}\n\nQuestion: ${question}`,
    },
  ];

  try {
    const stream = await engine.chat.completions.create({
      messages,
      stream: true,
      temperature: 0.2,
      max_tokens: 600,
    });

    for await (const chunk of stream) {
      const tok = chunk.choices[0]?.delta?.content;
      if (tok) self.postMessage({ id, type: 'token', token: tok });
    }
  } catch {
    self.postMessage({ id, type: 'token', token: formatFallback(question, chunks) });
  }

  self.postMessage({ id, type: 'done' });
}

function formatFallback(question, chunks) {
  if (!chunks.length) return 'No relevant content found in your documents.';
  const lines = chunks.map((c, i) =>
    `**[${i + 1}] ${c.file_name ?? 'doc'} — p.${c.page ?? '?'}**\n> ${c.content.slice(0, 300)}`
  );
  return `Most relevant passages for *"${question}"*:\n\n${lines.join('\n\n')}\n\n*(Load Gemma 3n with WebGPU for AI-generated answers)*`;
}

function progress(message, value) {
  self.postMessage({ type: 'progress', message, value });
}
