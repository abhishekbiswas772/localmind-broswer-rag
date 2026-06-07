// ─────────────────────────────────────────────────────────────────────────────
// benchmark.js — query latency benchmark (ES module)
//
// Run from the browser console AFTER uploading your test documents:
//   import('./benchmark.js').then(m => m.runBenchmark(app))
//
// Relies on window.kpiLog, which App.submitQuery() appends one row to per query.
// ─────────────────────────────────────────────────────────────────────────────

// 5 varied queries grounded in the bundled test-assets/ kit (Transformer paper +
// JFK speech). All are answerable, so each run exercises a full retrieve→generate.
const BENCHMARK_QUERIES = [
  'What problem with recurrent models does the Transformer aim to solve?',
  'How is scaled dot-product attention computed?',
  'What datasets were used to evaluate the Transformer on machine translation?',
  'How many layers are in the encoder and decoder stacks?',
  'What does the speaker ask citizens to do for their country?'
];
const RUNS_PER_QUERY = 4; // 5 x 4 = 20 total runs

export async function runBenchmark(appInstance) {
  const runs = [];
  let runId = 0;

  for (let queryId = 0; queryId < BENCHMARK_QUERIES.length; queryId++) {
    const queryText = BENCHMARK_QUERIES[queryId];

    for (let r = 0; r < RUNS_PER_QUERY; r++) {
      // 1. Make sure we aren't blocked by a stale busy flag.
      appInstance.busy = false;

      // a. Set the input value to the query
      const input = document.getElementById('query-input');
      input.value = queryText;

      // b. Submit and  c. wait for completion (poll the busy flag)
      const before = window.kpiLog.length;
      const p = appInstance.submitQuery();
      await waitUntil(() => appInstance.busy === true, 3000);    // entered the run
      await waitUntil(() => appInstance.busy === false, 180000); // run finished
      await p.catch(() => {});

      // d. Parse the last row from window.kpiLog (the run we just completed)
      const k = window.kpiLog.length > before
        ? window.kpiLog[window.kpiLog.length - 1]
        : {};

      // e. Store the parsed timings
      runs.push({
        runId,
        queryId,
        queryText,
        embedMs:    num(k.embedMs),
        searchMs:   num(k.searchMs),
        llmFirstMs: num(k.llmFirstMs),
        llmTotalMs: num(k.llmTotalMs),
        totalMs:    num(k.totalMs),
      });
      runId++;

      // f. Cool down between runs
      await sleep(1000);
    }
  }

  // 3. Raw CSV — one row per run
  const rawRows = [
    'run_id,query_id,query_text,embed_ms,search_ms,llm_first_token_ms,llm_total_ms,total_ms'
  ];
  for (const run of runs) {
    rawRows.push([
      run.runId,
      run.queryId,
      csv(run.queryText),
      run.embedMs,
      run.searchMs,
      run.llmFirstMs,
      run.llmTotalMs,
      run.totalMs,
    ].join(','));
  }

  // 4. Per-metric stats
  const METRICS = [
    { key: 'embedMs',    name: 'embed_ms' },
    { key: 'searchMs',   name: 'search_ms' },
    { key: 'llmFirstMs', name: 'llm_first_token_ms' },
    { key: 'llmTotalMs', name: 'llm_total_ms' },
    { key: 'totalMs',    name: 'total_ms' },
  ];

  // 5. Summary CSV — one row per metric
  const summaryRows = ['metric,mean,min,max,p95'];
  let summaryTotal = null;
  for (const m of METRICS) {
    const values = runs.map(run => run[m.key]);
    const s = stats(values);
    if (m.key === 'totalMs') summaryTotal = s;
    summaryRows.push(
      `${m.name},${s.mean.toFixed(1)},${s.min.toFixed(1)},${s.max.toFixed(1)},${s.p95.toFixed(1)}`
    );
  }

  // 6. Download both CSVs
  downloadCsv('localmind_benchmark_raw.csv', rawRows.join('\n'));
  downloadCsv('localmind_benchmark_summary.csv', summaryRows.join('\n'));

  // 7. Console summary
  console.log(
    `BENCHMARK_DONE|runs:${runs.length}|` +
    `mean_total_ms:${summaryTotal.mean.toFixed(1)}|` +
    `p95_total_ms:${summaryTotal.p95.toFixed(1)}`
  );

  return { runs, summary: summaryRows };
}

// ── stats ────────────────────────────────────────────────────────────────────
function stats(values) {
  const n = values.length;
  if (n === 0) return { mean: 0, min: 0, max: 0, p95: 0 };
  const sum = values.reduce((a, b) => a + b, 0);
  const sorted = [...values].sort((a, b) => a - b);
  return {
    mean: sum / n,
    min: Math.min(...values),
    max: Math.max(...values),
    p95: sorted[Math.floor(0.95 * n)] ?? sorted[n - 1],
  };
}

// ── helpers ──────────────────────────────────────────────────────────────────
function num(v) { return typeof v === 'number' && isFinite(v) ? v : 0; }

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

async function waitUntil(pred, timeout) {
  const start = performance.now();
  while (!pred()) {
    if (performance.now() - start > timeout) return false;
    await sleep(50);
  }
  return true;
}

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
