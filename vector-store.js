const DB_NAME = 'localmind-v1';
const DB_VERSION = 1;
const CHUNKS_STORE = 'chunks';

export class VectorStore {
  constructor() {
    this.db = null;
    this.cache = []; // Float32Arrays kept in RAM for fast cosine search
  }

  async init() {
    this.db = await openDB();
    const all = await idbGetAll(this.db, CHUNKS_STORE);
    this.cache = all.map(e => ({ ...e, _vec: new Float32Array(e.vector) }));
    return this.cache.length;
  }

  async add(content, type, vector, meta) {
    const entry = {
      chunk_id:  crypto.randomUUID(),
      file_id:   meta.file_id,
      file_name: meta.file_name,
      type,          // 'text' | 'image'
      content,       // text string OR data-url
      vector:    Array.from(vector), // plain array — IDB handles serialisation
      page:      meta.page ?? null,
      created_at: Date.now(),
    };
    await idbPut(this.db, CHUNKS_STORE, entry);
    this.cache.push({ ...entry, _vec: new Float32Array(vector) });
    return entry.chunk_id;
  }

  // Returns top-k results with their score
  search(queryVector, k = 3) {
    if (this.cache.length === 0) return [];
    const q = new Float32Array(queryVector);
    return this.cache
      .map(e => ({ ...e, score: cosine(q, e._vec) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, k);
  }

  async removeFile(fileId) {
    await idbDeleteByFileId(this.db, fileId);
    this.cache = this.cache.filter(e => e.file_id !== fileId);
  }

  async clearAll() {
    await idbClear(this.db, CHUNKS_STORE);
    this.cache = [];
  }

  get size() { return this.cache.length; }
}

// ── Cosine similarity ────────────────────────────────────────────────────────
function cosine(a, b) {
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na  += a[i] * a[i];
    nb  += b[i] * b[i];
  }
  const d = Math.sqrt(na) * Math.sqrt(nb);
  return d === 0 ? 0 : dot / d;
}

// ── IndexedDB helpers ────────────────────────────────────────────────────────
function openDB() {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = e => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(CHUNKS_STORE)) {
        const s = db.createObjectStore(CHUNKS_STORE, { keyPath: 'chunk_id' });
        s.createIndex('by_file', 'file_id', { unique: false });
      }
    };
    req.onsuccess = e => resolve(e.target.result);
    req.onerror   = () => reject(req.error);
  });
}

function idbGetAll(db, store) {
  return new Promise((resolve, reject) => {
    const req = db.transaction(store, 'readonly').objectStore(store).getAll();
    req.onsuccess = () => resolve(req.result);
    req.onerror   = () => reject(req.error);
  });
}

function idbPut(db, store, entry) {
  return new Promise((resolve, reject) => {
    const req = db.transaction(store, 'readwrite').objectStore(store).put(entry);
    req.onsuccess = () => resolve();
    req.onerror   = () => reject(req.error);
  });
}

function idbDeleteByFileId(db, fileId) {
  return new Promise((resolve, reject) => {
    const tx    = db.transaction(CHUNKS_STORE, 'readwrite');
    const store = tx.objectStore(CHUNKS_STORE);
    const req   = store.index('by_file').openCursor(IDBKeyRange.only(fileId));
    req.onsuccess = e => {
      const cursor = e.target.result;
      if (cursor) { cursor.delete(); cursor.continue(); }
      else resolve();
    };
    req.onerror = () => reject(req.error);
  });
}

function idbClear(db, store) {
  return new Promise((resolve, reject) => {
    const req = db.transaction(store, 'readwrite').objectStore(store).clear();
    req.onsuccess = () => resolve();
    req.onerror   = () => reject(req.error);
  });
}
