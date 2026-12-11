/**
 * PROJECT ATLAS — Persistent Engineering Black Box Store (Level 2)
 *
 * Works both as:
 *   1. An ESM module imported by `cli/validate.js` and `apps/dashboard/src/main.js`
 *      (browser-safe: uses dynamic `node:fs` in Node and `fetch` in browser).
 *   2. A CLI query tool:
 *        node candidate/black-box/store.js --summary
 *        node candidate/black-box/store.js --verified
 *        node candidate/black-box/store.js --debunked
 *        node candidate/black-box/store.js --search <term>
 */

export const BLACK_BOX_STATUS = {
  implemented: true,
  storeFile: 'candidate/black-box/handover.json',
  message: 'Persistent Level 2 Black Box handover active (verified facts vs. debunked claims).',
};

const isNodeRuntime =
  typeof process !== 'undefined' && Boolean(process.versions && process.versions.node);

async function getHandoverPaths() {
  const pathMod = await import('node:path');
  const urlMod = await import('node:url');
  const dir = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
  return {
    jsonPath: pathMod.join(dir, 'handover.json'),
  };
}

async function readHandoverFromDisk() {
  if (isNodeRuntime) {
    const fs = await import('node:fs');
    const { jsonPath } = await getHandoverPaths();
    const raw = fs.readFileSync(jsonPath, 'utf8');
    return JSON.parse(raw);
  }
  const resp = await fetch(new URL('./handover.json', import.meta.url));
  if (!resp.ok) {
    throw new Error(`Failed to fetch handover.json (${resp.status})`);
  }
  return resp.json();
}

async function writeHandoverToDisk(data) {
  if (!isNodeRuntime) {
    throw new Error('Writing handover.json to disk is only supported in Node.js.');
  }
  const fs = await import('node:fs');
  const { jsonPath } = await getHandoverPaths();
  fs.writeFileSync(jsonPath, JSON.stringify(data, null, 2), 'utf8');
}

function normalizeEntries(data) {
  const verified = (data.verified_facts || []).map((f) => ({
    ...f,
    kind: 'verified_fact',
    status: 'verified',
  }));
  const debunked = (data.debunked_or_outdated_claims || []).map((d) => ({
    ...d,
    kind: 'debunked_or_outdated_claim',
  }));
  return [...verified, ...debunked];
}

/**
 * Save a contextual engineering record persistently into `handover.json`.
 * @param {object} entry
 */
export async function saveEntry(entry) {
  if (!entry || typeof entry !== 'object') {
    return { ok: false, implemented: true, message: 'Entry must be a non-null object.' };
  }
  const data = await readHandoverFromDisk();
  const isDebunked = entry.kind === 'debunked_or_outdated_claim' || entry.status === 'outdated' || entry.status === 'false';
  const targetList = isDebunked ? data.debunked_or_outdated_claims : data.verified_facts;
  const record = {
    id: entry.id || `CUSTOM-${targetList.length + 1}`,
    ...entry,
    savedAt: new Date().toISOString(),
  };
  const existingIdx = targetList.findIndex((item) => item.id === record.id);
  if (existingIdx >= 0) {
    targetList[existingIdx] = record;
  } else {
    targetList.push(record);
  }
  data.updatedAt = new Date().toISOString();
  await writeHandoverToDisk(data);
  return { ok: true, implemented: true, entry: record };
}

/**
 * List all stored verified facts and debunked/outdated claims from `handover.json`.
 */
export async function listEntries() {
  const data = await readHandoverFromDisk();
  const entries = normalizeEntries(data);
  return {
    ok: true,
    implemented: true,
    count: entries.length,
    verifiedCount: (data.verified_facts || []).length,
    debunkedCount: (data.debunked_or_outdated_claims || []).length,
    entries,
  };
}

/**
 * Query handover entries by kind/status, search term, or citation.
 * @param {{ term?: string, kind?: string, status?: string }} [query]
 */
export async function queryEntries(query = {}) {
  const data = await readHandoverFromDisk();
  let entries = normalizeEntries(data);

  if (query.kind) {
    entries = entries.filter((e) => e.kind === query.kind);
  }
  if (query.status) {
    entries = entries.filter((e) => e.status === query.status);
  }
  if (query.term) {
    const q = String(query.term).toLowerCase();
    entries = entries.filter((e) => JSON.stringify(e).toLowerCase().includes(q));
  }

  return {
    ok: true,
    implemented: true,
    count: entries.length,
    entries,
  };
}

/**
 * Generate a concise shift-handover summary for a fresh engineering / AI agent session.
 */
export async function exportHandover() {
  const data = await readHandoverFromDisk();
  return {
    ok: true,
    implemented: true,
    summary: {
      robot: data.robot,
      updatedAt: data.updatedAt,
      overview: data.summary,
      verifiedFactsCount: (data.verified_facts || []).length,
      debunkedClaimsCount: (data.debunked_or_outdated_claims || []).length,
      verified_facts: data.verified_facts,
      debunked_or_outdated_claims: data.debunked_or_outdated_claims,
      workcell_changes: data.workcell_changes,
      key_files: data.key_files,
      next_actions: data.next_actions,
    },
  };
}

// CLI execution when invoked directly via `node candidate/black-box/store.js ...`
if (isNodeRuntime) {
  (async () => {
    const urlMod = await import('node:url');
    const pathMod = await import('node:path');
    const argv1 = process.argv[1] ? pathMod.resolve(process.argv[1]) : '';
    const selfPath = pathMod.resolve(urlMod.fileURLToPath(import.meta.url));

    if (argv1 === selfPath) {
      const args = process.argv.slice(2);
      const asJson = args.includes('--json');

      if (args.includes('--verified')) {
        const res = await queryEntries({ kind: 'verified_fact' });
        if (asJson) console.log(JSON.stringify(res, null, 2));
        else {
          console.log(`\n=== Verified Facts (${res.count}) ===`);
          for (const f of res.entries) {
            console.log(`- [${f.id}] (${f.category}) ${f.claim} [Citations: ${(f.citations || []).join(', ')}]`);
          }
        }
      } else if (args.includes('--debunked')) {
        const res = await queryEntries({ kind: 'debunked_or_outdated_claim' });
        if (asJson) console.log(JSON.stringify(res, null, 2));
        else {
          console.log(`\n=== Debunked / Outdated Claims (${res.count}) ===`);
          for (const d of res.entries) {
            console.log(`- [${d.id}] (${d.status.toUpperCase()} · ${d.sourceRecord}) Claimed: "${d.claimed}" -> Truth: ${d.verifiedTruth} [Citations: ${(d.citations || []).join(', ')}]`);
          }
        }
      } else if (args.includes('--search')) {
        const idx = args.indexOf('--search');
        const term = args[idx + 1] || '';
        const res = await queryEntries({ term });
        if (asJson) console.log(JSON.stringify(res, null, 2));
        else {
          console.log(`\n=== Search "${term}" (${res.count} matches) ===`);
          for (const e of res.entries) {
            console.log(`- [${e.id}] (${e.kind}) ${e.claim || e.claimed}`);
          }
        }
      } else {
        const res = await exportHandover();
        if (asJson) console.log(JSON.stringify(res, null, 2));
        else {
          const s = res.summary;
          console.log(`\n=== ATLAS Black Box Handover (${s.robot}) ===`);
          console.log(s.overview);
          console.log(`Verified Facts: ${s.verifiedFactsCount} | Debunked/Outdated Claims: ${s.debunkedClaimsCount}`);
          console.log('\nNext Actions:');
          s.next_actions.forEach((a, i) => console.log(`  ${i + 1}. ${a}`));
          console.log('');
        }
      }
    }
  })();
}
