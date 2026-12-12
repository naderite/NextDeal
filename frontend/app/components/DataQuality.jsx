import { ExternalLink, FileSearch, GitCompare, RefreshCw, Search, Upload } from 'lucide-react';
import { api } from '../lib/api';
import { Empty, Json, Pill, ScoreBar, SectionHead, StatusPill, fmt } from './ui';

function safeParse(text) {
  try { return JSON.parse(text); } catch { return null; }
}

function RecordColumn({ title, record }) {
  return (
    <div className="compare-col">
      <span className="compare-title">{title}</span>
      {record && typeof record === 'object'
        ? <dl className="compare-fields">{Object.entries(record).map(([k, v]) => <div key={k}><dt>{fmt(k)}</dt><dd className="mono">{String(v)}</dd></div>)}</dl>
        : <span className="muted small">Not available</span>}
    </div>
  );
}

function Batch({ b }) {
  return (
    <li className="batch-card">
      <div className="batch-head">
        <StatusPill status={b.status} />
        <span className="batch-line">Batch {b.id} · {b.status} · {b.findings.length} findings</span>
      </div>
      {b.findings.length > 0 && (
        <ul className="findings">
          {b.findings.map((f, i) => (
            <li key={i}><span className="mono">row {f.row}</span><span className="mono">{f.field}</span><span>{fmt(f.rule)}</span><Pill tone={f.severity === 'error' ? 'orange' : 'neutral'} className="pill-xs">{f.severity}</Pill></li>
          ))}
        </ul>
      )}
      <details className="disclosure"><summary>Trace</summary><Json data={{ findings: b.findings, trace: b.trace }} /></details>
    </li>
  );
}

export default function DataQuality({ ctx }) {
  const { busy, act, artifact, setArtifact, batchText, setBatchText, batches, pairText, setPairText, pairResult, setPairResult, duplicates, question, setQuestion, sources, setSources } = ctx;
  const pair = pairResult ? safeParse(pairText) : null;
  return (
    <div className="stack">
      <div className="grid-2">
        <section className="card">
          <SectionHead title="Quality gate and pipeline" />
          <details className="disclosure">
            <summary>Controlled model refresh</summary>
            <Json data={artifact} />
            <div className="button-row">
              <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => act(() => api('/artifacts/refresh', {}), 'Candidate refresh scheduled. Refresh this view shortly to inspect the promotion gate.')}>Train and validate candidate</button>
              <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => act(async () => setArtifact(await api('/artifacts')))}><RefreshCw aria-hidden="true" />Refresh status</button>
            </div>
          </details>
          <p className="muted small">Import demo client records. Invalid batches are quarantined; repeated imports are idempotent.</p>
          <label className="field-label" htmlFor="batch-json">Batch records</label>
          <textarea id="batch-json" aria-label="Batch records JSON" className="code-area" value={batchText} onChange={e => setBatchText(e.target.value)} spellCheck={false} />
          <div className="button-row">
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => act(() => api('/pipeline', { records: JSON.parse(batchText) }), 'Batch checked and recorded')}><Upload aria-hidden="true" />Check and import</button>
            <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => act(() => api('/pipeline', { records: JSON.parse(batchText), simulate_transient_failure: true }), 'Recovery scenario recorded')}>Test transient recovery</button>
          </div>
          <h3 className="subhead">Recent batches</h3>
          {batches.length ? <ul className="batch-list">{batches.map(b => <Batch key={b.id} b={b} />)}</ul> : <Empty icon={Upload}>No batch has been checked yet.</Empty>}
        </section>

        <section className="card">
          <SectionHead title="Identity deduplication" />
          <p className="muted small">Compare records of the same client type. Confirmation retains an auditable canonical mapping.</p>
          <label className="field-label" htmlFor="pair-json">Record pair</label>
          <textarea id="pair-json" aria-label="Duplicate pair JSON" className="code-area" value={pairText} onChange={e => setPairText(e.target.value)} spellCheck={false} />
          <div className="button-row">
            <button type="button" className="btn btn-primary" disabled={busy} onClick={() => act(async () => setPairResult(await api('/duplicates/check', JSON.parse(pairText))))}><GitCompare aria-hidden="true" />Compare records</button>
          </div>
          {pairResult && (
            <div className="compare">
              <div className="compare-summary">
                <Pill tone={pairResult.decision === 'duplicate' ? 'orange' : pairResult.decision === 'review' ? 'navy-outline' : 'neutral'}>{fmt(pairResult.decision)}</Pill>
                <ScoreBar value={pairResult.score} max={1} tone="navy" label={'Match score ' + Number(pairResult.score).toFixed(2)} />
              </div>
              <div className="compare-grid">
                <RecordColumn title="Left record" record={pair?.left} />
                <RecordColumn title="Right record" record={pair?.right} />
              </div>
              {pairResult.evidence?.length > 0 && <div className="chips">{pairResult.evidence.map(e => <Pill key={e} tone="blue">{e}</Pill>)}</div>}
              <details className="disclosure"><summary>Raw result</summary><Json data={pairResult} /></details>
            </div>
          )}
          <h3 className="subhead">Review queue</h3>
          {duplicates.length ? (
            <ul className="dup-list">
              {duplicates.map(d => (
                <li className="dup-card" key={d.id}>
                  <div className="dup-ids">
                    <code className="mono-chip">{d.left_id}</code>
                    <GitCompare className="dup-vs" aria-label="compared with" />
                    <code className="mono-chip">{d.right_id}</code>
                    <StatusPill status={d.status} />
                  </div>
                  <ScoreBar value={d.score} max={1} tone="navy" label={'Score ' + d.score + ' · ' + d.status} />
                  {d.evidence?.length > 0 && <div className="chips">{d.evidence.map(e => <Pill key={e} tone="outline" className="pill-xs">{e}</Pill>)}</div>}
                  {d.status === 'pending' && (
                    <div className="button-row">
                      <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => act(() => api('/duplicates/' + d.id, { confirmed: true }))}>Confirm duplicate</button>
                      <button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => act(() => api('/duplicates/' + d.id, { confirmed: false }))}>Keep distinct</button>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          ) : <Empty icon={GitCompare}>No duplicate pair is waiting for review.</Empty>}
        </section>
      </div>

      <section className="card">
        <SectionHead title="Search the evidence library" />
        <div className="toolbar">
          <div className="search-field">
            <Search aria-hidden="true" />
            <input aria-label="Evidence question" value={question} onChange={e => setQuestion(e.target.value)} placeholder="What protection is described for business property?" />
          </div>
          <button type="button" className="btn btn-primary" disabled={busy || !question.trim()} onClick={() => act(async () => setSources(await api('/search?q=' + encodeURIComponent(question))))}>Search sources</button>
        </div>
        {sources ? <>
          <p className="muted small">{sources.method} · {sources.limitation}</p>
          <ul className="source-list source-grid">
            {sources.passages.map(p => (
              <li className="source-card" key={p.chunk_id}>
                <div className="source-head"><FileSearch aria-hidden="true" /><strong>{p.title}</strong></div>
                <code className="mono-chip">{p.chunk_id}</code>
                <details className="disclosure"><summary>Passage</summary><p className="passage">{p.text}</p></details>
                <div className="source-foot"><a href={p.url} target="_blank" rel="noreferrer">Original source <ExternalLink aria-hidden="true" /></a></div>
              </li>
            ))}
          </ul>
          {!sources.passages.length && <Empty icon={FileSearch}>No supporting passages found.</Empty>}
        </> : <Empty icon={FileSearch}>Ask a question to search the saved official product pages.</Empty>}
      </section>
    </div>
  );
}
