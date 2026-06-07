import { VectorStore } from './vector-store.js';

// ─────────────────────────────────────────────────────────────────────────────
// Memory KPI log — header row pushed once; App.logMemory() appends data rows.
// (CSV header kept on a single line so the column row isn't broken by a newline.)
// ─────────────────────────────────────────────────────────────────────────────
window.memLog = [];
window.memLog.push(
  'timestamp,label,heap_used_mb,heap_total_mb,chunks_in_cache,vectors_ram_mb'
);

// Per-query timing log — one object per completed query. Consumed by benchmark.js
// (which reads the last row after each run). Populated in App.submitQuery().
window.kpiLog = [];

// Per-file ingestion log — one object per indexed file. Populated in processFile().
window.ingestLog = [];

// ─────────────────────────────────────────────────────────────────────────────
// Supported MIME types → file category
// ─────────────────────────────────────────────────────────────────────────────
const TYPE_MAP = {
  'application/pdf':  'pdf',
  'image/png':        'image',
  'image/jpeg':       'image',
  'image/gif':        'image',
  'image/webp':       'image',
  'image/bmp':        'image',
  'audio/mpeg':       'audio',
  'audio/wav':        'audio',
  'audio/ogg':        'audio',
  'audio/mp4':        'audio',
  'audio/flac':       'audio',
  'audio/webm':       'audio',
  'video/mp4':        'video',
  'video/webm':       'video',
  'video/ogg':        'video',
  'video/quicktime':  'video',
  'text/plain':       'text',
  'text/markdown':    'text',
  'text/csv':         'text',
};

const EXT_MAP = {
  pdf:'pdf', txt:'text', md:'text', csv:'text',
  png:'image', jpg:'image', jpeg:'image', gif:'image', webp:'image', bmp:'image',
  mp3:'audio', wav:'audio', ogg:'audio', flac:'audio',
  mp4:'video', webm:'video', mov:'video',
};

const CHUNK_SIZE = 600;
const CHUNK_OVERLAP = 80;

// ─────────────────────────────────────────────────────────────────────────────
// WorkerProxy — promise-based wrapper + streaming support
// ─────────────────────────────────────────────────────────────────────────────
class WorkerProxy {
  constructor(url, isModule = true) {
    this.w = new Worker(url, isModule ? { type: 'module' } : {});
    this.pending = new Map();
    this.onprogress = null;

    this.w.onmessage = ({ data }) => {
      if (data.type === 'progress') { this.onprogress?.(data); return; }

      const p = this.pending.get(data.id);
      if (!p) return;

      if (data.type === 'token') { p.onToken?.(data.token); return; }
      if (data.type === 'done')  { p.resolve(null); this.pending.delete(data.id); return; }

      this.pending.delete(data.id);
      data.error ? p.reject(new Error(data.error)) : p.resolve(data.result);
    };

    this.w.onerror = e => console.error('Worker error', e);
  }

  call(type, payload = {}) {
    return new Promise((resolve, reject) => {
      const id = crypto.randomUUID();
      this.pending.set(id, { resolve, reject });
      this.w.postMessage({ id, type, payload });
    });
  }

  stream(type, payload, onToken) {
    return new Promise((resolve, reject) => {
      const id = crypto.randomUUID();
      this.pending.set(id, { resolve, reject, onToken });
      this.w.postMessage({ id, type, payload });
    });
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// App
// ─────────────────────────────────────────────────────────────────────────────
class App {
  constructor() {
    this.store = new VectorStore();
    this.files = new Map();   // fileId → {id, name, type, status, chunkCount}

    this.ready   = { embed: false, llm: false, vision: false, audio: false };
    this.busy    = false;
    this.listening = false;
    this.recognition = null;
    this.queryIndex = 0;

    this.workers = {
      embed: new WorkerProxy('./workers/embed-worker.js'),
      audio: new WorkerProxy('./workers/audio-worker.js'),
      llm:   new WorkerProxy('./workers/llm-worker.js'),
    };
  }

  async boot() {
    // PDF.js — runs on main thread (needs document)
    if (window.pdfjsLib) {
      pdfjsLib.GlobalWorkerOptions.workerSrc =
        'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';
    }

    // Restore persisted chunks from IndexedDB
    const count = await this.store.init();
    this.updateChunkCount();
    if (count > 0) {
      this.addMessage('system', `↑ ${count} chunks restored from last session.`);
    }

    this.bindUI();
    this.initSpeech();
    this.loadModels();          // fire-and-forget
  }

  // ── Memory KPI logging ───────────────────────────────────────────────────────
  async logMemory(label) {
    let heapUsed = 0, heapTotal = 0;
    if (performance.memory) {
      heapUsed  = (performance.memory.usedJSHeapSize  / 1048576).toFixed(1);
      heapTotal = (performance.memory.totalJSHeapSize / 1048576).toFixed(1);
    }
    const chunks    = this.store.size;
    const vectorsMb = ((chunks * 768 * 4) / 1048576).toFixed(2);
    window.memLog.push(
      `${Date.now()},"${label}",${heapUsed},${heapTotal},${chunks},${vectorsMb}`
    );
  }

  // ── Model loading ──────────────────────────────────────────────────────────
  async loadModels() {
    // Embedding model (nomic-embed-text-v1.5, 768d)
    this.setStatus('embed', 'loading', 'Downloading nomic-embed-text…', 0);
    this.workers.embed.onprogress = d =>
      this.setStatus('embed', 'loading', d.message, d.value);

    try {
      await this.workers.embed.call('init');
      this.ready.embed = true;
      this.setStatus('embed', 'ready', 'nomic-text ready — 768d');
      this.logMemory('embed_model_loaded');
    } catch (e) {
      this.setStatus('embed', 'error', 'Embed model failed');
    }

    // LLM (Gemma 3n → Gemma 2B → Phi)
    this.setStatus('llm', 'loading', 'Loading Gemma 3n…', 0);
    this.workers.llm.onprogress = d =>
      this.setStatus('llm', 'loading', d.message, d.value);

    try {
      const { engineType } = await this.workers.llm.call('init');
      this.ready.llm = true;
      const isAI = engineType === 'webllm';
      this.setStatus('llm', isAI ? 'ready' : 'warn',
        isAI ? 'Gemma 3n ready (WebGPU)' : 'Retrieval-only mode');
      this.logMemory('llm_model_loaded');
    } catch {
      this.setStatus('llm', 'warn', 'LLM unavailable');
    }
  }

  // ── UI binding ─────────────────────────────────────────────────────────────
  bindUI() {
    const zone  = document.getElementById('drop-zone');
    const input = document.getElementById('file-input');

    zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('drag-over'); });
    zone.addEventListener('dragleave', ()  => zone.classList.remove('drag-over'));
    zone.addEventListener('drop', e => {
      e.preventDefault(); zone.classList.remove('drag-over');
      this.handleFiles([...e.dataTransfer.files]);
    });

    document.getElementById('browse-btn').addEventListener('click', () => input.click());
    input.addEventListener('change', e => this.handleFiles([...e.target.files]));

    const send = () => this.submitQuery();
    document.getElementById('send-btn').addEventListener('click', send);
    document.getElementById('query-input').addEventListener('keydown', e => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
    });
    document.getElementById('query-input').addEventListener('input', e => {
      e.target.style.height = 'auto';
      e.target.style.height = Math.min(e.target.scrollHeight, 120) + 'px';
    });

    document.getElementById('voice-btn').addEventListener('click', () => this.toggleVoice());
    document.getElementById('clear-btn')?.addEventListener('click', () => this.clearAll());
    document.getElementById('export-btn')?.addEventListener('click', () => this.exportKpis());

    // Mobile sidebar drawer
    const sidebar = document.getElementById('sidebar');
    const overlay = document.getElementById('sidebar-overlay');
    const closeDrawer = () => {
      sidebar.classList.remove('open');
      overlay.classList.remove('show');
    };
    document.getElementById('menu-btn')?.addEventListener('click', () => {
      sidebar.classList.toggle('open');
      overlay.classList.toggle('show');
    });
    overlay?.addEventListener('click', closeDrawer);
    // Picking a file or browsing on mobile should dismiss the drawer
    input.addEventListener('change', closeDrawer);
    document.getElementById('browse-btn').addEventListener('click', closeDrawer);

    // Image source lightbox — close on click or Escape
    const lightbox = document.getElementById('lightbox');
    lightbox?.addEventListener('click', () => lightbox.classList.remove('show'));
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape') {
        lightbox?.classList.remove('show');
        closeDrawer();
      }
    });
  }

  openLightbox(src) {
    const lightbox = document.getElementById('lightbox');
    if (!lightbox) return;
    lightbox.querySelector('img').src = src;
    lightbox.classList.add('show');
  }

  // ── Export ───────────────────────────────────────────────────────────────────
  exportKpis() {
    // 1. Query KPI — per-query latency breakdown (from window.kpiLog)
    const queryRows = [
      'timestamp,query_index,query_text,embed_ms,search_ms,llm_first_token_ms,llm_total_ms,total_ms'
    ];
    for (const k of window.kpiLog) {
      queryRows.push([
        k.ts, k.queryIndex, csvField(k.queryText),
        k.embedMs, k.searchMs, k.llmFirstMs, k.llmTotalMs, k.totalMs,
      ].join(','));
    }

    // 2. Ingest KPI — per-file indexing cost (from window.ingestLog)
    const ingestRows = [
      'timestamp,file_name,type,size_kb,chunks,ingest_ms,ms_per_chunk'
    ];
    for (const g of window.ingestLog) {
      ingestRows.push([
        g.ts, csvField(g.file_name), g.type, g.size_kb, g.chunks, g.ingestMs, g.msPerChunk,
      ].join(','));
    }

    // 3. Memory KPI — snapshot "now" first so the CSV reflects current heap/cache
    this.logMemory('export');

    const files = [
      ['localmind_query_kpi.csv',  queryRows.join('\n')],
      ['localmind_ingest_kpi.csv', ingestRows.join('\n')],
      ['localmind_memory_kpi.csv', window.memLog.join('\n')],
    ];

    // The FIRST download must run synchronously inside the click handler so it
    // stays in the user-gesture context (browsers block downloads that aren't).
    // The rest are staggered; Brave/Chrome may ask to allow multiple downloads.
    downloadCsv(files[0][0], files[0][1]);
    for (let i = 1; i < files.length; i++) {
      setTimeout(() => downloadCsv(files[i][0], files[i][1]), i * 600);
    }

    this.addMessage('system',
      `Exporting 3 KPI CSVs → check your Downloads folder ` +
      `(query: ${window.kpiLog.length} rows · ingest: ${window.ingestLog.length} rows · ` +
      `memory: ${window.memLog.length - 1} rows). ` +
      `If Brave shows "Allow multiple automatic downloads", click Allow — ` +
      `otherwise only the first CSV arrives.`);
  }

  // ── File handling ──────────────────────────────────────────────────────────
  handleFiles(files) {
    for (const f of files) {
      const type = TYPE_MAP[f.type] ?? EXT_MAP[f.name.split('.').pop()?.toLowerCase()];
      if (!type) { this.addMessage('system', `Unsupported: ${f.name}`); continue; }
      this.processFile(f, type);           // run in background, don't await
    }
  }

  async processFile(file, fileType) {
    const file_id   = crypto.randomUUID();
    const file_name = file.name;

    const entry = { id: file_id, name: file_name, type: fileType, status: 'processing', chunkCount: 0 };
    this.files.set(file_id, entry);
    this.renderFileList();

    try {
      // Wait for embed model (not counted toward ingest time)
      if (!this.ready.embed) await this.waitFor('embed');

      let chunks = 0;
      const tIngest = performance.now();   // time the indexing work itself

      if (fileType === 'pdf') {
        chunks = await this.ingestPdf(file, file_id, file_name);

      } else if (fileType === 'text') {
        chunks = await this.ingestText(file, file_id, file_name);

      } else if (fileType === 'image') {
        chunks = await this.ingestImage(file, file_id, file_name);

      } else if (fileType === 'audio' || fileType === 'video') {
        chunks = await this.ingestAudioVideo(file, file_id, file_name);
      }

      const ingestMs = performance.now() - tIngest;

      entry.status     = 'ready';
      entry.chunkCount = chunks;

      // Record ingestion KPI for export
      window.ingestLog.push({
        ts:        Date.now(),
        file_name,
        type:      fileType,
        size_kb:   +(file.size / 1024).toFixed(1),
        chunks,
        ingestMs:  +ingestMs.toFixed(1),
        msPerChunk: chunks ? +(ingestMs / chunks).toFixed(1) : 0,
      });

      this.logMemory('after_ingest_' + file_name);
    } catch (err) {
      entry.status = 'error';
      entry.error  = err.message;
      console.error(`Error processing ${file_name}:`, err);
    }

    this.renderFileList();
    this.updateChunkCount();
  }

  // ── Ingestion helpers ──────────────────────────────────────────────────────
  async ingestPdf(file, file_id, file_name) {
    const buffer = await file.arrayBuffer();
    const pdf = await pdfjsLib.getDocument({ data: new Uint8Array(buffer) }).promise;

    const textChunks = [];

    for (let p = 1; p <= pdf.numPages; p++) {
      const page    = await pdf.getPage(p);
      const content = await page.getTextContent();
      const text    = content.items.map(i => i.str).join(' ').replace(/\s+/g, ' ').trim();

      if (text.length > 20) {
        splitText(text, CHUNK_SIZE, CHUNK_OVERLAP).forEach(chunk =>
          textChunks.push({ text: chunk, page: p })
        );
      }
    }

    await this.embedAndStore(
      textChunks.map(c => c.text),
      textChunks.map(c => ({ file_id, file_name, page: c.page })),
      'text'
    );

    return textChunks.length;
  }

  async ingestText(file, file_id, file_name) {
    const text   = await file.text();
    const chunks = splitText(text, CHUNK_SIZE, CHUNK_OVERLAP);
    await this.embedAndStore(
      chunks,
      chunks.map((_, i) => ({ file_id, file_name, page: i + 1 })),
      'text'
    );
    return chunks.length;
  }

  async ingestImage(file, file_id, file_name) {
    const dataUrl = await toDataUrl(file);
    let count = 0;

    // 1. OCR → text embedding
    const ocrText = await this.runOcr(dataUrl);
    if (ocrText.trim().length > 10) {
      await this.embedAndStore([ocrText], [{ file_id, file_name, page: 1 }], 'text');
      count++;
    }

    // 2. Vision embedding (nomic-embed-vision-v1.5)
    count += await this.storeImageEmbed(dataUrl, file_id, file_name, 1);
    return count;
  }

  async ingestAudioVideo(file, file_id, file_name) {
    // Lazy-load Whisper only when needed
    if (!this.ready.audio) {
      const el = document.getElementById('status-audio');
      if (el) el.style.display = 'flex';
      this.workers.audio.onprogress = d => this.setStatus('audio', 'loading', d.message, d.value);
      await this.workers.audio.call('init');
      this.ready.audio = true;
      this.setStatus('audio', 'ready', 'Whisper ready');
    }

    const audioCtx = new AudioContext({ sampleRate: 16000 });
    const buffer   = await file.arrayBuffer();
    let decoded;
    try {
      decoded = await audioCtx.decodeAudioData(buffer);
    } catch {
      this.addMessage('system', `Could not decode audio in ${file.name}`);
      return 0;
    }

    this.setStatus('audio', 'loading', `Transcribing ${file.name}…`, 0);
    const samples = decoded.getChannelData(0);   // Float32Array — keep it typed
    const { text } = await this.workers.audio.call('transcribe', {
      audioData: samples, sampleRate: 16000,
    });
    this.setStatus('audio', 'ready', 'Transcription done');

    if (!text.trim()) {
      this.addMessage('system', `No speech detected in ${file.name}`);
      return 0;
    }

    const chunks = splitText(text, CHUNK_SIZE, CHUNK_OVERLAP);
    await this.embedAndStore(
      chunks,
      chunks.map((_, i) => ({ file_id, file_name, page: i + 1 })),
      'text'
    );
    return chunks.length;
  }

  // ── Embed + store helpers ──────────────────────────────────────────────────
  async embedAndStore(texts, metas, type) {
    // nomic requires task prefix:
    //   documents  → "search_document: {text}"
    //   queries    → "search_query: {text}"   (handled in submitQuery)
    const prefixed = texts.map(t => `search_document: ${t}`);
    const embeddings = await this.workers.embed.call('embed-text', { texts: prefixed });

    for (let i = 0; i < texts.length; i++) {
      await this.store.add(texts[i], type, embeddings[i], metas[i]);
    }
  }

  async storeImageEmbed(dataUrl, file_id, file_name, page) {
    if (!this.ready.vision) {
      try {
        await this.workers.embed.call('init-vision');
        this.ready.vision = true;
      } catch {
        return 0;
      }
    }
    const emb = await this.workers.embed.call('embed-image', { dataUrl });
    await this.store.add(dataUrl, 'image', emb, { file_id, file_name, page });
    return 1;
  }

  async runOcr(dataUrl) {
    if (typeof Tesseract === 'undefined') return '';
    try {
      const { data: { text } } = await Tesseract.recognize(dataUrl, 'eng');
      return text.trim();
    } catch { return ''; }
  }

  // ── Query pipeline ─────────────────────────────────────────────────────────
  async submitQuery() {
    const input = document.getElementById('query-input');
    const q = input.value.trim();
    if (!q || this.busy) return;

    input.value = '';
    input.style.height = 'auto';
    this.addMessage('user', q);

    if (this.store.size === 0) {
      this.addMessage('assistant', 'Upload some documents first — I have nothing to search yet.');
      return;
    }
    if (!this.ready.embed) {
      this.addMessage('assistant', 'Embedding model is still loading, please wait a moment.');
      return;
    }

    this.busy = true;
    const bubble = this.addMessage('assistant', '', true);
    const tStart = performance.now();

    try {
      // 1. Embed question with query prefix
      const tEmbed = performance.now();
      const [qVec] = await this.workers.embed.call('embed-text', {
        texts: [`search_query: ${q}`],
      });
      const embedMs = performance.now() - tEmbed;

      // 2. Retrieve top-3 chunks (text OR image — same 768d space)
      const tSearch = performance.now();
      const results = this.store.search(qVec, 3);
      const searchMs = performance.now() - tSearch;

      if (!results.length) {
        this.setText(bubble, 'No relevant content found in your documents.');
        this.speakText('No relevant content found.');
        return;
      }

      // 3. Show source chips + image thumbnails
      this.renderSources(bubble, results);

      // 4. Stream answer from Gemma 3n
      const textEl = bubble.querySelector('.msg-text');
      textEl.textContent = '';
      bubble.querySelector('.thinking-dot')?.remove();

      let full = '';
      let llmFirstMs = 0;
      const tLlm = performance.now();
      await this.workers.llm.stream(
        'generate',
        { question: q, chunks: results },
        tok => {
          if (!full) llmFirstMs = performance.now() - tLlm;   // time to first token
          full += tok;
          textEl.innerHTML = md(full);
          bubble.scrollIntoView({ block: 'end', behavior: 'smooth' });
        }
      );
      const llmTotalMs = performance.now() - tLlm;
      const totalMs    = performance.now() - tStart;

      // Record per-query timing for benchmark.js (last row = most recent run)
      window.kpiLog.push({
        ts:         Date.now(),
        queryIndex: this.queryIndex,
        queryText:  q,
        embedMs:    +embedMs.toFixed(1),
        searchMs:   +searchMs.toFixed(1),
        llmFirstMs: +llmFirstMs.toFixed(1),
        llmTotalMs: +llmTotalMs.toFixed(1),
        totalMs:    +totalMs.toFixed(1),
      });

      this.speakText(full.replace(/\*\*/g, '').replace(/\*/g, '').slice(0, 500));
    } catch (err) {
      this.setText(bubble, `Error: ${err.message}`);
    } finally {
      this.busy = false;
      this.logMemory('after_query_' + this.queryIndex);
      this.queryIndex++;
    }
  }

  // ── Voice I/O ──────────────────────────────────────────────────────────────
  initSpeech() {
    const SR = window.SpeechRecognition ?? window.webkitSpeechRecognition;
    if (!SR) return;
    this.recognition = new SR();
    this.recognition.lang = 'en-US';
    this.recognition.interimResults = true;
    this.recognition.onresult = e => {
      const t = [...e.results].map(r => r[0].transcript).join('');
      document.getElementById('query-input').value = t;
    };
    this.recognition.onend = () => {
      this.listening = false;
      document.getElementById('voice-btn').classList.remove('listening');
      this.submitQuery();
    };
    this.recognition.onerror = () => {
      this.listening = false;
      document.getElementById('voice-btn').classList.remove('listening');
    };
  }

  toggleVoice() {
    if (!this.recognition) {
      this.addMessage('system', 'Voice input needs Chrome (Web Speech API).');
      return;
    }
    if (this.listening) {
      this.recognition.stop();
    } else {
      this.listening = true;
      document.getElementById('voice-btn').classList.add('listening');
      this.recognition.start();
    }
  }

  speakText(text) {
    if (!window.speechSynthesis || !text) return;
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    window.speechSynthesis.speak(u);
  }

  // ── UI helpers ─────────────────────────────────────────────────────────────
  addMessage(role, text, thinking = false) {
    const msgs = document.getElementById('messages');
    msgs.querySelector('.welcome-message')?.remove();

    const el = document.createElement('div');
    el.className = `message message-${role}`;

    const av = document.createElement('div');
    av.className = 'message-avatar';
    av.textContent = role === 'user' ? 'You' : role === 'assistant' ? 'AI' : 'i';

    const bubble = document.createElement('div');
    bubble.className = 'message-bubble';

    if (thinking) {
      const dot = document.createElement('span');
      dot.className = 'thinking-dot';
      dot.innerHTML = '<span></span><span></span><span></span>';
      bubble.appendChild(dot);
    }

    const textEl = document.createElement('div');
    textEl.className = 'msg-text';
    if (text) textEl.innerHTML = role === 'assistant' ? md(text) : esc(text);
    bubble.appendChild(textEl);

    // Copy-to-clipboard on AI answers (reads text at click time, so it works
    // after streaming finishes too).
    if (role === 'assistant') {
      const copy = document.createElement('button');
      copy.className = 'copy-btn';
      copy.type = 'button';
      copy.textContent = 'Copy';
      copy.title = 'Copy answer';
      copy.addEventListener('click', async () => {
        const txt = textEl.textContent.trim();
        if (!txt) return;
        try {
          await navigator.clipboard.writeText(txt);
          copy.textContent = 'Copied';
          copy.classList.add('copied');
          setTimeout(() => { copy.textContent = 'Copy'; copy.classList.remove('copied'); }, 1500);
        } catch {
          copy.textContent = 'Failed';
          setTimeout(() => { copy.textContent = 'Copy'; }, 1500);
        }
      });
      bubble.appendChild(copy);
    }

    el.appendChild(av);
    el.appendChild(bubble);
    msgs.appendChild(el);
    el.scrollIntoView({ block: 'end', behavior: 'smooth' });
    return el;
  }

  setText(msgEl, text) {
    msgEl.querySelector('.thinking-dot')?.remove();
    msgEl.querySelector('.msg-text').innerHTML = md(text);
  }

  renderSources(msgEl, results) {
    const box = document.createElement('div');
    box.className = 'sources';
    box.innerHTML = '<div class="src-label">Sources</div>';

    results.forEach(r => {
      if (r.type === 'image') {
        const thumb = document.createElement('img');
        thumb.className = 'src-thumb';
        thumb.src = r.content;
        thumb.title = `${r.file_name} — p.${r.page ?? '?'} (click to enlarge)`;
        thumb.addEventListener('click', () => this.openLightbox(r.content));
        box.appendChild(thumb);
      } else {
        const chip = document.createElement('span');
        chip.className = 'src-chip';
        chip.textContent = `${r.file_name} — p.${r.page ?? '?'}`;
        chip.title = r.content.slice(0, 200);
        box.appendChild(chip);
      }
    });

    msgEl.querySelector('.message-bubble').insertBefore(box, msgEl.querySelector('.msg-text'));
  }

  renderFileList() {
    const c = document.getElementById('files-container');
    if (this.files.size === 0) {
      c.innerHTML = '<div class="empty-state">No documents yet</div>';
      return;
    }
    c.innerHTML = '';
    for (const [id, f] of this.files) {
      const el = document.createElement('div');
      el.className = `file-item file-${f.status}`;
      el.innerHTML = `
        <span class="file-icon">${fileIcon(f.type)}</span>
        <div class="file-info">
          <div class="file-name" title="${esc(f.name)}">${esc(f.name)}</div>
          <div class="file-meta">${f.chunkCount} chunks · ${f.status}</div>
        </div>
        <button class="file-remove" title="Remove">×</button>
      `;
      el.querySelector('.file-remove').addEventListener('click', async () => {
        await this.store.removeFile(id);
        this.files.delete(id);
        this.renderFileList();
        this.updateChunkCount();
      });
      c.appendChild(el);
    }
  }

  async clearAll() {
    await this.store.clearAll();
    this.files.clear();
    this.renderFileList();
    this.updateChunkCount();
    document.getElementById('messages').innerHTML = `
      <div class="welcome-message">
        <div class="welcome-icon">◈</div>
        <h2>Ready to help</h2>
        <p>Upload documents and ask anything about them.</p>
        <p class="privacy-note">🔒 Nothing leaves your device. No API key. No cost.</p>
      </div>`;
  }

  updateChunkCount() {
    document.getElementById('chunk-count').textContent =
      `${this.store.size} chunk${this.store.size !== 1 ? 's' : ''} indexed`;
  }

  setStatus(model, state, message, value) {
    const el = document.getElementById(`status-${model}`);
    if (!el) return;
    el.dataset.state = state;
    el.querySelector('.status-label').textContent = message;
    if (value !== undefined) {
      el.querySelector('.status-bar-fill').style.width = `${value}%`;
    }
  }

  waitFor(key) {
    return new Promise(resolve => {
      const t = setInterval(() => {
        if (this.ready[key]) { clearInterval(t); resolve(); }
      }, 300);
    });
  }
}

// ── Utilities ─────────────────────────────────────────────────────────────────
// Quote a CSV field so embedded commas/quotes/newlines don't break columns.
function csvField(v) {
  return `"${String(v ?? '').replace(/"/g, '""')}"`;
}

function downloadCsv(filename, csvText) {
  const blob = new Blob([csvText], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  // Revoke LATER — revoking immediately can leave the download stuck "pending"
  // because the blob is freed before the browser finishes reading it.
  setTimeout(() => URL.revokeObjectURL(url), 30000);
}

function esc(s) {
  return String(s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function md(text) {
  return esc(text)
    .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>')
    .replace(/\*(.+?)\*/g,     '<em>$1</em>')
    .replace(/`(.+?)`/g,       '<code>$1</code>')
    .replace(/\n\n+/g, '</p><p>')
    .replace(/\n/g,    '<br>')
    .replace(/^/, '<p>').replace(/$/, '</p>');
}

function fileIcon(t) {
  return { pdf:'📄', image:'🖼️', audio:'🎵', video:'🎬', text:'📝' }[t] ?? '📎';
}

function toDataUrl(file) {
  return new Promise(r => {
    const fr = new FileReader();
    fr.onload = e => r(e.target.result);
    fr.readAsDataURL(file);
  });
}

function splitText(text, size, overlap) {
  const out = [];
  let start = 0;
  text = text.replace(/\s+/g, ' ').trim();
  while (start < text.length) {
    const end = Math.min(start + size, text.length);
    out.push(text.slice(start, end));
    if (end === text.length) break;
    start = end - overlap;
  }
  return out;
}

// ── Boot ──────────────────────────────────────────────────────────────────────
const app = new App();
window.app = app;   // expose for console-driven test-retrieval.js / benchmark.js
app.boot();
