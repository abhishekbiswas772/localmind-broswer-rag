// Use legacy build — works reliably in module workers across all CDNs
importScripts('https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js');

// Give pdf.js its own sub-worker (Chrome supports nested workers)
pdfjsLib.GlobalWorkerOptions.workerSrc =
  'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

const CHUNK_SIZE = 600;
const OVERLAP = 80;

self.onmessage = async ({ data }) => {
  const { id, type, payload } = data;
  try {
    let result;
    if (type === 'process') {
      result = await extractPdf(payload.buffer);
    }
    self.postMessage({ id, result });
  } catch (err) {
    self.postMessage({ id, error: err.message });
  }
};

async function extractPdf(buffer) {
  const doc = await pdfjsLib.getDocument({ data: new Uint8Array(buffer) }).promise;
  const chunks = [];

  for (let p = 1; p <= doc.numPages; p++) {
    const page = await doc.getPage(p);

    // Extract text
    const content = await page.getTextContent();
    const pageText = content.items
      .map(i => i.str)
      .join(' ')
      .replace(/\s+/g, ' ')
      .trim();

    if (pageText.length > 20) {
      chunkText(pageText, CHUNK_SIZE, OVERLAP).forEach((chunk, i) =>
        chunks.push({ type: 'text', text: chunk, page: p, chunkIndex: i })
      );
    }

    // Extract embedded images (best-effort)
    try {
      const ops = await page.getOperatorList();
      const seen = new Set();
      for (let i = 0; i < ops.fnArray.length; i++) {
        if (ops.fnArray[i] === pdfjsLib.OPS.paintImageXObject) {
          const key = ops.argsArray[i][0];
          if (seen.has(key)) continue;
          seen.add(key);
          try {
            const imgObj = await new Promise(resolve => page.objs.get(key, resolve));
            if (imgObj && imgObj.width > 80 && imgObj.height > 80) {
              const canvas = new OffscreenCanvas(imgObj.width, imgObj.height);
              const ctx = canvas.getContext('2d');
              ctx.putImageData(
                new ImageData(new Uint8ClampedArray(imgObj.data), imgObj.width, imgObj.height),
                0, 0
              );
              const blob = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.75 });
              const dataUrl = await blobToBase64(blob);
              chunks.push({ type: 'image', text: `[Image on page ${p}]`, dataUrl, page: p });
            }
          } catch (_) {}
        }
      }
    } catch (_) {}
  }

  return chunks;
}

function chunkText(text, size, overlap) {
  const out = [];
  let start = 0;
  while (start < text.length) {
    const end = Math.min(start + size, text.length);
    out.push(text.slice(start, end));
    if (end === text.length) break;
    start = end - overlap;
  }
  return out;
}

async function blobToBase64(blob) {
  const buf   = await blob.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let b64 = '';
  for (let i = 0; i < bytes.length; i += 8192) {
    b64 += String.fromCharCode(...bytes.subarray(i, i + 8192));
  }
  return `data:image/jpeg;base64,${btoa(b64)}`;
}
