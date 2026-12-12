import {
  AlertTriangle, Bot, CheckCircle2, Clock3, Cpu, ExternalLink, FileText, Inbox as InboxIcon, Info, MessagesSquare, PenLine, Plus,
  Send, Sparkles, Timer, Wrench, XCircle,
} from 'lucide-react';
import { api } from '../lib/api';
import { Empty, Json, Pill, Skeleton, StatusPill, cx, fmt } from './ui';

const ROLE_LABEL = { client: 'Client', system: 'System · renewal trigger' };

function Thread({ messages }) {
  return (
    <ol className="thread" aria-label="Conversation">
      {messages.map(m => (
        <li className={'bubble bubble-' + (m.role === 'client' ? 'client' : m.role === 'system' ? 'system' : 'advisor')} key={m.id}>
          <span className="bubble-role">{ROLE_LABEL[m.role] || 'Advisor · simulated dispatch'}</span>
          <p>{m.body}</p>
          <time className="bubble-time">{new Date(m.created_at).toLocaleString()}</time>
        </li>
      ))}
    </ol>
  );
}

function Drafting() {
  return (
    <div className="drafting" aria-live="polite">
      <div className="drafting-head">
        <span className="icon-circle small ai" aria-hidden="true"><Sparkles /></span>
        <div><strong>AI is drafting…</strong><small>Calling tools, searching sources and running the quality check.</small></div>
        <span className="dots" aria-hidden="true"><i /><i /><i /></span>
      </div>
      <Skeleton lines={5} />
    </div>
  );
}

function YesNo({ ok, label }) {
  return (
    <Pill tone={ok ? 'blue' : 'orange-outline'} icon={ok ? CheckCircle2 : XCircle}>{ok ? label : 'Not ' + label.toLowerCase()}</Pill>
  );
}

function Quality({ quality }) {
  if (!quality || !('grounded' in quality)) {
    return (
      <div className="quality-manual">
        <Pill tone="dashed" icon={Info}>{quality?.status || 'Not model evaluated'}</Pill>
        {quality?.human_review_required && <small className="muted">Human review required.</small>}
      </div>
    );
  }
  const claims = quality.unsupported_claims || [];
  return (
    <div className="quality">
      <div className="chips">
        <YesNo ok={quality.grounded} label="Grounded" />
        <YesNo ok={quality.relevant} label="Relevant" />
        <YesNo ok={quality.professional} label="Professional" />
        <Pill tone={claims.length ? 'orange' : 'blue'} icon={claims.length ? AlertTriangle : CheckCircle2}>
          {claims.length ? claims.length + ' unsupported claim' + (claims.length > 1 ? 's' : '') : 'No unsupported claims'}
        </Pill>
      </div>
      {quality.rationale && <p className="rationale">{quality.rationale}</p>}
      {claims.length > 0 && <ul className="claims">{claims.map((c, i) => <li key={i}>{c}</li>)}</ul>}
      <details className="disclosure"><summary>Raw judge output</summary><Json data={quality} /></details>
    </div>
  );
}

function ToolTimeline({ trace }) {
  if (!trace?.length) return <p className="muted small">No tool calls recorded for this draft.</p>;
  return (
    <ol className="timeline">
      {trace.map((t, i) => (
        <li key={i} className={cx('timeline-item', !t.valid && 'invalid')}>
          <span className="timeline-dot" aria-hidden="true">{t.valid ? <CheckCircle2 /> : <AlertTriangle />}</span>
          <div className="timeline-body">
            <div className="timeline-head">
              <code className="tool-name">{t.tool}</code>
              <span className={cx('validity', t.valid ? 'ok' : 'bad')}>{t.valid ? 'valid' : 'invalid'}</span>
              {t.elapsed_seconds !== undefined && <span className="duration"><Timer aria-hidden="true" />{t.elapsed_seconds}s</span>}
            </div>
            <code className="tool-args">{JSON.stringify(t.arguments ?? {})}</code>
            <details className="disclosure"><summary>Result{t.round ? ' · round ' + t.round : ''}</summary><Json data={t.result ?? t} /></details>
          </div>
        </li>
      ))}
    </ol>
  );
}

function Sources({ passages }) {
  if (!passages?.length) return <p className="muted small">No source passages cited.</p>;
  return (
    <ul className="source-list">
      {passages.map(p => (
        <li className="source-card" key={p.chunk_id}>
          <div className="source-head">
            <FileText aria-hidden="true" />
            <strong>{p.title}</strong>
          </div>
          <code className="mono-chip">{p.chunk_id}</code>
          <details className="disclosure"><summary>Passage</summary><p className="passage">{p.text}</p></details>
          <div className="source-foot">
            <a href={p.url} target="_blank" rel="noreferrer">Original source <ExternalLink aria-hidden="true" /></a>
            <Pill tone="outline">Public product information</Pill>
          </div>
        </li>
      ))}
    </ul>
  );
}

export default function Inbox({ ctx }) {
  const {
    cases, clients, selectedCase, activeDraft, active, draftText, setDraftText, reply, setReply, reason, setReason, busy, health,
    newClient, setNewClient, subject, setSubject, message, setMessage, act, openCase, createCase, loading,
  } = ctx;
  const processing = selectedCase?.status === 'processing';

  return (
    <div className="inbox">
      {/* Column 1 — case list */}
      <section className="card case-list" aria-labelledby="cases-title">
        <div className="section-head">
          <h2 id="cases-title">Conversations</h2>
          <Pill tone="neutral">{cases.length}</Pill>
        </div>
        <div className="row-list">
          {loading && <Skeleton lines={6} />}
          {cases.map(c => (
            <button type="button" className={cx('case-row', selectedCase?.id === c.id && 'selected')} aria-current={selectedCase?.id === c.id ? 'true' : undefined} key={c.id} onClick={() => act(() => openCase(c.id))}>
              <strong>{c.subject}</strong>
              <small>{c.label}</small>
              <StatusPill status={c.status} />
            </button>
          ))}
          {!loading && !cases.length && <Empty icon={InboxIcon}>No conversations yet. Create one below.</Empty>}
        </div>
        <details className="disclosure new-case">
          <summary><Plus className="inline-icon" aria-hidden="true" /> New conversation</summary>
          <div className="form">
            <label>Client<select value={newClient} onChange={e => setNewClient(e.target.value)}>{clients.map(c => <option key={c.id} value={c.id}>{c.label}</option>)}</select></label>
            <label>Subject<input value={subject} onChange={e => setSubject(e.target.value)} /></label>
            <label>Client message<textarea value={message} onChange={e => setMessage(e.target.value)} /></label>
            <button type="button" className="btn btn-primary" disabled={busy || !message.trim()} onClick={() => act(() => createCase(newClient, message, subject))}>Create case</button>
          </div>
        </details>
      </section>

      {/* Column 2 — conversation */}
      <section className="card conversation">
        {!selectedCase ? <Empty icon={MessagesSquare}>Select a conversation or create a new case.</Empty> : <>
          <div className="section-head">
            <div className="section-head-text">
              <h2>{selectedCase.subject}</h2>
              <small className="muted">{selectedCase.client.label} · <span className="mono">{selectedCase.client_id || selectedCase.client.id}</span></small>
            </div>
            <StatusPill status={selectedCase.status} />
          </div>
          {selectedCase.error && <div className="banner banner-error"><AlertTriangle className="banner-icon" aria-hidden="true" /><div>{selectedCase.error}</div></div>}
          <Thread messages={selectedCase.messages} />
          <div className="run-bar">
            <button type="button" className="btn btn-primary" disabled={busy || processing || !health?.ollama?.available} onClick={() => act(async () => { await api('/cases/' + selectedCase.id + '/run', {}); await openCase(selectedCase.id); })}>
              <Bot aria-hidden="true" />{processing ? 'Agent is working…' : activeDraft ? 'Regenerate with agent' : 'Run local assistant'}
            </button>
            <span className="muted small">Live tools · grounded draft · quality check</span>
            {health && !health.ollama?.available && <span className="hint"><Info className="inline-icon" aria-hidden="true" /> Local model unavailable. You can still write a manual draft.</span>}
          </div>
          <div className="reply-box">
            <label>Simulate the next client reply<textarea value={reply} onChange={e => setReply(e.target.value)} /></label>
            <button type="button" className="btn btn-secondary" disabled={busy || !reply.trim() || processing} onClick={() => act(async () => { await api('/cases/' + selectedCase.id + '/messages', { body: reply }); setReply(''); await openCase(selectedCase.id); })}>Add reply</button>
          </div>
        </>}
      </section>

      {/* Column 3 — draft and evidence */}
      <div className="draft-column">
        {selectedCase && (
          <section className="card draft-card" aria-labelledby="draft-title">
            {processing ? <Drafting /> : activeDraft ? <>
              <div className="section-head">
                <h3 id="draft-title">Response draft</h3>
                <div className="chips"><Pill tone="neutral">Version {activeDraft.version}</Pill><StatusPill status={activeDraft.status} /></div>
              </div>
              <textarea aria-label="Response draft" className="draft-area" value={draftText} disabled={!active || processing} onChange={e => setDraftText(e.target.value)} />
              <div className="action-bar">
                <div className="action-reason">
                  <input aria-label="Decision reason" placeholder="Reason for rejection or escalation" value={reason} onChange={e => setReason(e.target.value)} />
                  {['reject', 'escalate'].map(action => (
                    <button type="button" className="btn btn-secondary" key={action} disabled={busy || activeDraft.status !== 'pending' || !reason.trim() || processing} onClick={() => act(async () => { await api('/drafts/' + activeDraft.id + '/decision', { action, reason }); await openCase(selectedCase.id); })}>
                      {action === 'reject' ? 'Reject' : 'Escalate'}
                    </button>
                  ))}
                </div>
                <div className="action-main">
                  <button type="button" className="btn btn-secondary" disabled={busy || !active || processing || draftText === activeDraft.body || !draftText.trim()} onClick={() => act(async () => { await api('/drafts/' + activeDraft.id + '/edit', { body: draftText }); await openCase(selectedCase.id); }, 'New draft version saved. Approval is required.')}>
                    <PenLine aria-hidden="true" />Save edit
                  </button>
                  <button type="button" className="btn btn-human" disabled={busy || activeDraft.status !== 'pending' || draftText !== activeDraft.body || processing} onClick={() => act(async () => { await api('/drafts/' + activeDraft.id + '/decision', { action: 'approve' }); await openCase(selectedCase.id); }, 'Draft approved. You can now simulate dispatch.')}>
                    <CheckCircle2 aria-hidden="true" />Approve
                  </button>
                  <button type="button" className="btn btn-human" disabled={busy || activeDraft.status !== 'approved' || draftText !== activeDraft.body || processing} onClick={() => act(async () => { await api('/drafts/' + activeDraft.id + '/dispatch', {}); await openCase(selectedCase.id); }, 'Message placed in the simulated outbox.')}>
                    <Send aria-hidden="true" />Simulate dispatch
                  </button>
                </div>
                {activeDraft.status !== 'approved' && <small className="muted action-hint">Dispatch unlocks once the current version is approved.</small>}
              </div>
            </> : <>
              <div className="section-head"><h3 id="draft-title">Response draft</h3><Pill tone="dashed">No draft yet</Pill></div>
              <Empty icon={PenLine}>Run the local assistant, or write the reply yourself.</Empty>
              <details className="disclosure manual-draft">
                <summary>Write a manual draft</summary>
                <div className="form">
                  <label>Advisor draft<textarea value={draftText} onChange={e => setDraftText(e.target.value)} /></label>
                  <button type="button" className="btn btn-primary" disabled={busy || !draftText.trim()} onClick={() => act(async () => { await api('/cases/' + selectedCase.id + '/manual-draft', { body: draftText }); await openCase(selectedCase.id); })}>Save manual draft for approval</button>
                </div>
              </details>
            </>}
          </section>
        )}

        <aside className="card evidence" aria-labelledby="evidence-title">
          <p className="eyebrow">Evidence panel</p>
          <h2 id="evidence-title">Behind the draft</h2>
          {!activeDraft ? <Empty icon={Wrench}>Tool results and sources appear here after the assistant runs.</Empty> : <>
            <div className="meta-row">
              <Pill tone={activeDraft.evidence.live ? 'blue' : 'neutral'} icon={activeDraft.evidence.live ? Cpu : PenLine}>{activeDraft.evidence.live ? 'Live Ollama run' : 'Manual draft'}</Pill>
              <span className="mono small">{activeDraft.evidence.model}</span>
              {activeDraft.evidence.elapsed_seconds !== undefined && <span className="duration"><Clock3 aria-hidden="true" />{activeDraft.evidence.elapsed_seconds}s</span>}
            </div>
            {activeDraft.evidence.context?.intent?.intent && <div className="evidence-block"><h3>Intent</h3><Pill tone="blue">{fmt(activeDraft.evidence.context.intent.intent)}</Pill></div>}
            <div className="evidence-block"><h3>Quality assessment</h3><Quality quality={activeDraft.quality} /></div>
            <div className="evidence-block"><h3>Tool activity</h3><ToolTimeline trace={activeDraft.evidence.trace} /></div>
            <div className="evidence-block"><h3>Supporting sources</h3><Sources passages={activeDraft.evidence.passages} /></div>
            <p className="muted small">The judge assists review. It does not certify contractual compliance.</p>
            <details className="disclosure">
              <summary>Record a human quality assessment</summary>
              <form className="form" onSubmit={ev => { ev.preventDefault(); const f = new FormData(ev.currentTarget); act(() => api('/drafts/' + activeDraft.id + '/human-review', { reviewer: f.get('reviewer'), grounded: f.get('grounded') === 'on', relevant: f.get('relevant') === 'on', professional: f.get('professional') === 'on', notes: f.get('notes') }), 'Human quality assessment recorded'); }}>
                <label>Reviewer name<input name="reviewer" required /></label>
                <div className="check-group">{['grounded', 'relevant', 'professional'].map(k => <label key={k} className="check-label"><input type="checkbox" name={k} />{fmt(k)}</label>)}</div>
                <label>Review notes<textarea name="notes" /></label>
                <button type="submit" className="btn btn-secondary" disabled={busy}>Save human assessment</button>
              </form>
            </details>
          </>}
        </aside>
      </div>
    </div>
  );
}
