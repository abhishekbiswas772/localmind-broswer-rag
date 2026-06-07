// ─────────────────────────────────────────────────────────────────────────────
// test-retrieval.js — retrieval accuracy harness (ES module)
//
// Run from the browser console after uploading your test files:
//   import('./test-retrieval.js').then(m => m.runTests(app.store, app.workers.embed))
//   import('./test-retrieval.js').then(m => m.runCrossModalTests(app.store, app.workers.embed))
// ─────────────────────────────────────────────────────────────────────────────

// Test cases grounded in the bundled test-assets/ kit:
//   attention-is-all-you-need.pdf  → text chunks  (the Transformer paper)
//   cat-photo.jpg                  → image chunk   (a cat photo, vision embedding)
//   jfk-speech.wav                 → text chunks   (JFK speech, Whisper transcript)
//
// NOTE: this app extracts only TEXT from PDFs, so "text-to-image" cases target the
// standalone image (cat-photo.jpg) — the only source that yields an image embedding.
export const TEST_CASES = [
  // ── 5 text-to-text (answers live in the PDF text) ─────────────────────────
  {
    query: 'What mechanism does the Transformer rely on instead of recurrence and convolutions?',
    expected_file: 'attention-is-all-you-need.pdf',
    expected_type: 'text',
    description: 'text to text — core architecture claim (self-attention)'
  },
  {
    query: 'How is scaled dot-product attention computed?',
    expected_file: 'attention-is-all-you-need.pdf',
    expected_type: 'text',
    description: 'text to text — attention formula'
  },
  {
    query: 'How many attention heads are used in multi-head attention?',
    expected_file: 'attention-is-all-you-need.pdf',
    expected_type: 'text',
    description: 'text to text — multi-head attention detail'
  },
  {
    query: 'How are positional encodings represented in the Transformer?',
    expected_file: 'attention-is-all-you-need.pdf',
    expected_type: 'text',
    description: 'text to text — sinusoidal positional encoding'
  },
  {
    query: 'What BLEU score did the Transformer achieve on English-to-German translation?',
    expected_file: 'attention-is-all-you-need.pdf',
    expected_type: 'text',
    description: 'text to text — translation results'
  },

  // ── 5 text-to-image (must retrieve the standalone cat image) ──────────────
  {
    query: 'a photograph of a cat',
    expected_file: 'cat-photo.jpg',
    expected_type: 'image',
    description: 'text to image — direct subject match'
  },
  {
    query: 'a close-up of a domestic cat looking at the camera',
    expected_file: 'cat-photo.jpg',
    expected_type: 'image',
    description: 'text to image — descriptive phrasing'
  },
  {
    query: 'a furry pet animal with whiskers',
    expected_file: 'cat-photo.jpg',
    expected_type: 'image',
    description: 'text to image — indirect description'
  },
  {
    query: 'a feline sitting indoors',
    expected_file: 'cat-photo.jpg',
    expected_type: 'image',
    description: 'text to image — synonym (feline)'
  },
  {
    query: 'a kitten or cat portrait',
    expected_file: 'cat-photo.jpg',
    expected_type: 'image',
    description: 'text to image — portrait phrasing'
  }
];

// Cross-modal cases — exercise text-query → non-text-chunk retrieval.
const CROSSMODAL_CASES = [
  {
    query: 'a cat or kitten',
    expect_type: 'image',
    description: 'text query should retrieve the cat image (cat-photo.jpg)'
  },
  {
    query: 'ask not what your country can do for you',
    expect_type: 'text',
    description: 'query should retrieve the JFK audio transcript chunk (jfk-speech.wav)'
  }
];

// ─────────────────────────────────────────────────────────────────────────────
// runTests — top-1 file + type match for each TEST_CASE.
// ─────────────────────────────────────────────────────────────────────────────
export async function runTests(store, embedWorker) {
  const rows = [
    'test_id,description,query,expected_file,expected_type,got_file,got_type,top1_score,top2_score,top3_score,pass'
  ];

  let passed = 0;
  let t2tPass = 0, t2tTotal = 0;   // text → text
  let t2iPass = 0, t2iTotal = 0;   // text → image

  for (let i = 0; i < TEST_CASES.length; i++) {
    const tc = TEST_CASES[i];

    // a. Embed query (nomic requires the search_query prefix)
    const vec = await embedWorker.call('embed-text', {
      texts: ['search_query: ' + tc.query]
    });

    // b. Retrieve top-3
    const results = store.search(vec[0], 3);
    const top1 = results[0] ?? {};

    // c/d/e. Compare top-1 file + type
    const gotFile = top1.file_name ?? '';
    const gotType = top1.type ?? '';
    const pass = gotFile === tc.expected_file && gotType === tc.expected_type;

    if (pass) passed++;
    if (tc.expected_type === 'text')  { t2tTotal++; if (pass) t2tPass++; }
    if (tc.expected_type === 'image') { t2iTotal++; if (pass) t2iPass++; }

    rows.push([
      i,
      csv(tc.description),
      csv(tc.query),
      csv(tc.expected_file),
      tc.expected_type,
      csv(gotFile),
      gotType,
      score(results[0]),
      score(results[1]),
      score(results[2]),
      pass
    ].join(','));
  }

  downloadCsv('localmind_retrieval_accuracy.csv', rows.join('\n'));

  const total  = TEST_CASES.length;
  const failed = total - passed;
  console.log(
    `ACCURACY|total:${total}|passed:${passed}|failed:${failed}|` +
    `text_to_text:${t2tPass}/${t2tTotal}|text_to_image:${t2iPass}/${t2iTotal}`
  );

  return { total, passed, failed, t2tPass, t2tTotal, t2iPass, t2iTotal };
}

// ─────────────────────────────────────────────────────────────────────────────
// runCrossModalTests — top-1 type match + any-in-top-5 for each CROSSMODAL_CASE.
// ─────────────────────────────────────────────────────────────────────────────
export async function runCrossModalTests(store, embedWorker) {
  const rows = [
    'crossmodal_test_id,description,query,expect_type,top1_type,top1_score,any_match_in_top5,pass'
  ];

  let passed = 0;     // top-1 type matches
  let top5Hits = 0;   // any of top-5 matches

  for (let i = 0; i < CROSSMODAL_CASES.length; i++) {
    const tc = CROSSMODAL_CASES[i];

    // 1. Embed query with search_query prefix
    const vec = await embedWorker.call('embed-text', {
      texts: ['search_query: ' + tc.query]
    });

    // 2. Retrieve top-5
    const results = store.search(vec[0], 5);
    const top1 = results[0] ?? {};

    // 3. top-1 type match  4. any of top-5 match
    const top1Type    = top1.type ?? '';
    const pass        = top1Type === tc.expect_type;
    const anyInTop5   = results.some(r => r.type === tc.expect_type);

    if (pass) passed++;
    if (anyInTop5) top5Hits++;

    rows.push([
      i,
      csv(tc.description),
      csv(tc.query),
      tc.expect_type,
      top1Type,
      score(results[0]),
      anyInTop5,
      pass
    ].join(','));
  }

  downloadCsv('localmind_crossmodal_accuracy.csv', rows.join('\n'));

  const total  = CROSSMODAL_CASES.length;
  const failed = total - passed;
  const top1Acc = total ? Math.round((passed   / total) * 100) : 0;
  const top5Acc = total ? Math.round((top5Hits / total) * 100) : 0;
  console.log(
    `CROSSMODAL|total:${total}|passed:${passed}|failed:${failed}|` +
    `top1_accuracy:${top1Acc}%|top5_accuracy:${top5Acc}%`
  );

  return { total, passed, failed, top1Acc, top5Acc };
}

// ── helpers ──────────────────────────────────────────────────────────────────
function score(r) {
  return (r && typeof r.score === 'number' ? r.score : 0).toFixed(4);
}

// Quote a CSV field and escape embedded quotes so commas/quotes don't break columns.
function csv(v) {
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
  URL.revokeObjectURL(url);
}
