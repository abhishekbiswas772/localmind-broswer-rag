import { pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3/dist/transformers.min.js';

let transcriber = null;

self.onmessage = async ({ data }) => {
  const { id, type, payload } = data;
  try {
    let result;
    if (type === 'init') {
      await initModel();
      result = { ready: true };
    } else if (type === 'transcribe') {
      result = await transcribe(payload.audioData, payload.sampleRate);
    }
    self.postMessage({ id, result });
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};

async function initModel() {
  self.postMessage({ type: 'progress', message: 'Loading Whisper model...', value: 0 });

  transcriber = await pipeline(
    'automatic-speech-recognition',
    'Xenova/whisper-tiny',
    {
      progress_callback: ({ progress }) => {
        self.postMessage({ type: 'progress', message: 'Downloading Whisper...', value: Math.round(progress || 0) });
      },
    }
  );

  self.postMessage({ type: 'progress', message: 'Whisper ready', value: 100 });
}

async function transcribe(audioData, sampleRate = 16000) {
  if (!transcriber) await initModel();

  // Whisper's feature extractor requires a Float32Array. Structured clone usually
  // preserves the typed array, but coerce defensively in case a plain Array arrives.
  const samples = audioData instanceof Float32Array
    ? audioData
    : Float32Array.from(audioData);

  const result = await transcriber(samples, {
    sampling_rate: sampleRate,
    return_timestamps: true,
    language: 'english',
  });

  const text = result.text || '';
  const chunks = result.chunks || [];
  return { text, chunks };
}
