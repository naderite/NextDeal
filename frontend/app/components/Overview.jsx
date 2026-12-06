import {
  ArrowRight, Building2, CalendarClock, ClipboardList, FileSearch, Inbox as InboxIcon, MessageSquare, Send, Sparkles, User, UserCheck, Users,
} from 'lucide-react';
import { api } from '../lib/api';
import { Empty, SectionHead, Skeleton, SkeletonRows, StatusPill, fmt } from './ui';

const FLOW = [
  { icon: MessageSquare, title: 'Client message', text: 'A client writes in, or a renewal falls due.', tone: 'system' },
  { icon: Sparkles, title: 'AI draft', text: 'The agent calls tools and cites official sources.', tone: 'system' },
  { icon: UserCheck, title: 'Advisor decision', text: 'You approve, edit, reject or escalate.', tone: 'human' },
  { icon: Send, title: 'Outbox', text: 'Only approved drafts are dispatched, simulated.', tone: 'done' },
];

export default function Overview({ ctx }) {
  const { pending, renewals, outbox, clients, cases, metrics, busy, report, setReport, setTab, act, openCase, loading } = ctx;
  const kpis = [
    [pending, 'Awaiting review', 'Your approval is the next step', ClipboardList, true],
    [renewals.filter(r => r.days_to_expiry >= 0 && r.days_to_expiry <= 45).length, 'Upcoming renewals', 'Within 45 days of demo date', CalendarClock],
    [outbox.length, 'Simulated messages', 'Approved and dispatched', Send],
    [clients.length, 'Client profiles', 'Corporate and individual extracts', Users],
  ];
  return (
    <div className="stack">
      <div className="kpi-grid">
        {kpis.map(([n, title, hint, Icon, human]) => (
          <article className={'card kpi' + (human ? ' kpi-human' : '')} key={title}>
            <span className="icon-circle" aria-hidden="true"><Icon /></span>
            <div className="kpi-body">
              <span className="kpi-label">{title}</span>
              {loading ? <span className="skeleton kpi-skeleton" aria-hidden="true" /> : <strong className="kpi-value">{n}</strong>}
              <small className="kpi-hint">{hint}</small>
            </div>
          </article>
        ))}
      </div>

      <section className="card flow" aria-labelledby="flow-title">
        <SectionHead id="flow-title" eyebrow="Workflow" title="How a case flows" />
        <ol className="flow-steps">
          {FLOW.map((step, i) => (
            <li key={step.title} className={'flow-step flow-' + step.tone}>
              <span className="icon-circle" aria-hidden="true"><step.icon /></span>
              <div><strong>{step.title}</strong><small>{step.text}</small></div>
              {i < FLOW.length - 1 && <ArrowRight className="flow-arrow" aria-hidden="true" />}
            </li>
          ))}
        </ol>
      </section>

      <div className="grid-2 grid-2-wide">
        <section className="card">
          <SectionHead title="Your next conversations">
            <button type="button" className="btn btn-link" onClick={() => setTab('Inbox')}>View inbox <ArrowRight aria-hidden="true" /></button>
          </SectionHead>
          {loading ? <SkeletonRows rows={4} /> : (
            <div className="row-list">
              {cases.slice(0, 6).map(c => (
                <button type="button" className="list-row" key={c.id} onClick={() => act(() => openCase(c.id))}>
                  <span className="icon-circle small" aria-hidden="true">{c.client_id.startsWith('pm') ? <Building2 /> : <User />}</span>
                  <span className="list-row-text"><strong>{c.subject}</strong><small>{c.label}</small></span>
                  <StatusPill status={c.status} />
                </button>
              ))}
              {!cases.length && <Empty icon={InboxIcon} action={<button type="button" className="btn btn-secondary" onClick={() => setTab('Inbox')}>Open inbox</button>}>Create a case from the inbox to begin.</Empty>}
            </div>
          )}
        </section>

        <section className="card card-tint hitl">
          <p className="eyebrow">Human in the loop</p>
          <h2>Evidence first.<br />Your decision, always.</h2>
          <p>NextDeal prepares a proposal using local models and source documents. Review the evidence, make it your own, then approve.</p>
          <button type="button" className="btn btn-primary" onClick={() => setTab('Inbox')}>Open advisor inbox</button>
          <div className="hitl-note">
            <FileSearch aria-hidden="true" />
            <span>Sources: saved public product pages.<br />Contractual exclusions require advisor confirmation.</span>
          </div>
        </section>
      </div>

      <section className="card">
        <SectionHead title="Observed activity">
          <button type="button" className="btn btn-secondary" disabled={busy} onClick={() => act(async () => setReport((await api('/monitoring/report', {})).report))}>Generate insight report</button>
        </SectionHead>
        {loading ? <Skeleton lines={3} /> : (
          <div className="activity">
            {Object.entries(metrics?.cases_by_status || {}).map(([s, n]) => (
              <div className="activity-row" key={s}>
                <span>{fmt(s)}</span>
                <div className="scorebar-track" aria-hidden="true"><i className="scorebar-fill fill-blue" style={{ width: Math.max(5, n / Math.max(1, cases.length) * 100) + '%' }} /></div>
                <strong>{n}</strong>
              </div>
            ))}
          </div>
        )}
        {report && <div className="prose">{report}</div>}
        <p className="muted small">These counts describe local demonstration activity. They do not measure real sales uplift.</p>
      </section>
    </div>
  );
}
