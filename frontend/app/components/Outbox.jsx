import { CheckCircle2, Mail, MessageSquareReply, Send } from 'lucide-react';
import { Empty, Pill, SectionHead, SkeletonRows } from './ui';

export default function Outbox({ ctx }) {
  const { outbox, act, openCase, setTab, loading } = ctx;
  return (
    <section className="card">
      <SectionHead title="Approved simulated dispatches"><Pill tone="neutral">{outbox.length} messages</Pill></SectionHead>
      {loading ? <SkeletonRows rows={3} /> : outbox.length ? (
        <ul className="mail-list">
          {outbox.map(o => (
            <li className="mail-card" key={o.id}>
              <div className="mail-head">
                <span className="icon-circle small" aria-hidden="true"><Mail /></span>
                <dl className="mail-meta">
                  <div><dt>To</dt><dd className="mono">{o.client_id}</dd></div>
                  <div><dt>Subject</dt><dd><strong>{o.subject}</strong></dd></div>
                  <div><dt>Date</dt><dd>Demo date {o.demo_date}</dd></div>
                </dl>
                <div className="chips mail-badges">
                  <Pill tone="dashed" icon={Send}>Simulated</Pill>
                  <Pill tone="blue" icon={CheckCircle2}>Advisor approved</Pill>
                </div>
              </div>
              <div className="mail-body">{o.body}</div>
              <div className="mail-foot">
                <button type="button" className="btn btn-secondary btn-sm" onClick={() => act(() => openCase(o.case_id))}><MessageSquareReply aria-hidden="true" />Continue conversation</button>
              </div>
            </li>
          ))}
        </ul>
      ) : (
        <Empty icon={Send} action={<button type="button" className="btn btn-secondary" onClick={() => setTab('Inbox')}>Open inbox</button>}>
          Approve a draft and simulate dispatch to see it here. No real email is sent.
        </Empty>
      )}
    </section>
  );
}
