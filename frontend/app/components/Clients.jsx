import { Building2, CalendarClock, ChevronRight, MessageSquarePlus, Search, SearchX, User, Users } from 'lucide-react';
import { api } from '../lib/api';
import { Empty, Pill, ScoreBar, SkeletonRows, cx, fmt } from './ui';

// Renewal action pills: escalate = orange (human attention), remind = navy, offer = blue, schedule = grey.
const ACTION_TONE = { escalate: 'orange-solid', remind: 'navy', offer: 'solid-blue', schedule: 'dashed' };

function RecommendationCard({ reco }) {
  const max = Math.max(...reco.recommendations.map(r => r.score), 0.0001);
  return (
    <section className="card card-inner" aria-labelledby="reco-title">
      <h3 id="reco-title">Recommended next products</h3>
      <div className="held">
        <span className="muted small">Existing portfolio:</span>
        {(reco.held || []).map(h => <Pill key={h} tone="outline">{h}</Pill>)}
        {!(reco.held || []).length && <span className="muted small">none recorded</span>}
      </div>
      <ol className="reco-list">
        {reco.recommendations.map((r, i) => (
          <li className="reco" key={r.product}>
            <span className="rank" aria-label={'Rank ' + (i + 1)}>{i + 1}</span>
            <div className="reco-main">
              <div className="reco-title">
                <strong>{r.product}</strong>
                <Pill tone={r.new_line ? 'blue' : 'outline'}>{r.new_line ? 'New line' : 'Same line'}</Pill>
              </div>
              <small className="muted">{r.line}</small>
              <div className="reco-score">
                <ScoreBar value={r.score} max={max} label="Relative ranking, not a probability" />
                <span className="mono score-num">{r.score.toFixed(3)}</span>
              </div>
            </div>
          </li>
        ))}
      </ol>
      {reco.reason && <p className="muted small">{reco.reason}.</p>}
      {reco.score_type && <p className="muted small">{reco.score_type}. {reco.policy}.</p>}
    </section>
  );
}

function RenewalCard({ renewal }) {
  return (
    <section className="card card-inner" aria-labelledby="renewal-title">
      <h3 id="renewal-title">Renewal actions</h3>
      <ul className="renewal-list">
        {renewal.contracts.map(c => (
          <li className="renewal-item" key={c.contract_id}>
            <div className="renewal-top">
              <div>
                <strong>{c.product}</strong>
                <small className="mono muted">{c.contract_id}</small>
              </div>
              <Pill tone={ACTION_TONE[c.action] || 'neutral'} className="action-pill">{String(c.action).toUpperCase()}</Pill>
            </div>
            <dl className="facts">
              <div><dt>Contact date</dt><dd>{c.scheduled_contact_date || 'Not scheduled'}</dd></div>
              <div><dt>Expiry date</dt><dd>{c.expiry_date}</dd></div>
              <div><dt>Days left</dt><dd>{c.days_to_expiry ?? 'Unknown'}</dd></div>
              <div><dt>Payment</dt><dd>{fmt(c.payment?.current_status) || 'Unknown'}</dd></div>
            </dl>
            {c.guarantee_suggestions?.length > 0 && (
              <div className="chips">
                <span className="muted small">Guarantee suggestions:</span>
                {c.guarantee_suggestions.map(g => <Pill key={g.guarantee} tone="blue" title={'Rule confidence ' + g.confidence}>{g.guarantee} · {Math.round(g.confidence * 100)}%</Pill>)}
              </div>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}

export default function Clients({ ctx }) {
  const { filtered, query, setQuery, kind, setKind, selectedClient, reco, renewal, busy, act, openClient, createCase, loading } = ctx;
  return (
    <div className="stack">
      <div className="toolbar card">
        <div className="search-field">
          <Search aria-hidden="true" />
          <input aria-label="Search clients" placeholder="Search client, sector or identifier…" value={query} onChange={e => setQuery(e.target.value)} />
        </div>
        <select aria-label="Client type" value={kind} onChange={e => setKind(e.target.value)}>
          <option value="">All client types</option><option value="corporate">Corporate</option><option value="individual">Individual</option>
        </select>
        <Pill tone="blue">{filtered.length} profiles</Pill>
      </div>

      <div className="split">
        <section className="card client-list" aria-label="Client list">
          {loading ? <SkeletonRows rows={7} /> : filtered.map(c => (
            <button type="button" className={cx('list-row', selectedClient?.id === c.id && 'selected')} aria-current={selectedClient?.id === c.id ? 'true' : undefined} key={c.id} onClick={() => act(() => openClient(c.id))}>
              <span className="icon-circle small" aria-hidden="true">{c.kind === 'corporate' ? <Building2 /> : <User />}</span>
              <span className="list-row-text"><strong>{c.label}</strong><small>{c.data.sector}</small></span>
              <ChevronRight className="row-chevron" aria-hidden="true" />
            </button>
          ))}
          {!loading && !filtered.length && (
            <Empty icon={SearchX} action={<button type="button" className="btn btn-secondary" onClick={() => { setQuery(''); setKind(''); }}>Clear search</button>}>No client matches this search.</Empty>
          )}
        </section>

        <section className="card client-detail">
          {!selectedClient ? <Empty icon={Users}>Select a client to inspect their profile and next best action.</Empty> : <>
            <div className="client-head">
              <span className="icon-circle large" aria-hidden="true">{selectedClient.kind === 'corporate' ? <Building2 /> : <User />}</span>
              <div className="client-head-text">
                <div className="chips">
                  <Pill tone="neutral">{selectedClient.kind}</Pill>
                  {selectedClient.data.persona && <Pill tone="blue">Persona: {selectedClient.data.persona}</Pill>}
                  <span className="mono-chip">{selectedClient.id}</span>
                </div>
                <h2>{selectedClient.label}</h2>
                {selectedClient.data.sector && <p className="muted">{selectedClient.data.sector}</p>}
              </div>
            </div>
            {!selectedClient.data.persona && selectedClient.data.product && <p>Product: {selectedClient.data.product}</p>}
            <p className="muted small">{selectedClient.data.provenance}</p>

            <div className="value-box">
              <strong className="value-score">{selectedClient.value.score}<small>/100</small></strong>
              <div>
                <span className="value-title">Outreach priority</span>
                <small className="muted">Explainable heuristic; not monetary customer value</small>
                <ScoreBar value={selectedClient.value.score} max={100} />
              </div>
            </div>
            <details className="disclosure">
              <summary>Score factors</summary>
              <dl className="factor-list">
                {Object.entries(selectedClient.value.factors || {}).map(([k, v]) => <div key={k}><dt>{fmt(k)}</dt><dd className="mono">{Number(v).toFixed(1)}</dd></div>)}
              </dl>
            </details>

            {reco && <RecommendationCard reco={reco} />}
            {renewal && <RenewalCard renewal={renewal} />}

            <div className="detail-actions">
              <button type="button" className="btn btn-primary" disabled={busy} onClick={() => act(() => createCase(selectedClient.id, selectedClient.kind === 'corporate' ? 'What additional insurance could suit our business?' : 'Please help me review my upcoming renewal and possible additional guarantees.', 'Advisor follow-up'))}>
                <MessageSquarePlus aria-hidden="true" />Start a conversation
              </button>
              {renewal && <span className="muted small"><CalendarClock className="inline-icon" aria-hidden="true" /> Renewal actions come from the historical demo date.</span>}
            </div>
          </>}
        </section>
      </div>
    </div>
  );
}
