import { AlertTriangle, CalendarClock, CalendarX2, Clock3, Hourglass, Info } from 'lucide-react';
import { api } from '../lib/api';
import { Empty, Pill, SectionHead, Skeleton, fmt } from './ui';

// Urgency is display-only, derived from days_to_expiry (the same field the original badge used).
function Days({ days }) {
  if (days === null || days === undefined) return <Pill tone="dashed">Unknown</Pill>;
  if (days < 0) return <Pill tone="orange-solid" icon={CalendarX2}>Expired {Math.abs(days)} d ago</Pill>;
  if (days < 30) return <Pill tone="orange" icon={AlertTriangle}>{days} days left</Pill>;
  if (days <= 45) return <Pill tone="navy-outline" icon={Clock3}>{days} days left</Pill>;
  return <Pill tone="neutral" icon={Hourglass}>{days} days left</Pill>;
}

export default function Renewals({ ctx }) {
  const { renewals, busy, act, setNotice, openClient, createCase, loading } = ctx;
  const known = renewals.filter(r => r.days_to_expiry !== null && r.days_to_expiry !== undefined);
  const summary = [
    ['Expired', known.filter(r => r.days_to_expiry < 0).length, 'orange'],
    ['Under 30 days', known.filter(r => r.days_to_expiry >= 0 && r.days_to_expiry < 30).length, 'orange'],
    ['30 to 45 days', known.filter(r => r.days_to_expiry >= 30 && r.days_to_expiry <= 45).length, 'navy'],
    ['Later', known.filter(r => r.days_to_expiry > 45).length, 'grey'],
  ];
  return (
    <div className="stack">
      <div className="mini-stats">
        {summary.map(([label, n, tone]) => (
          <div className={'card mini-stat tone-' + tone} key={label}><strong>{loading ? '–' : n}</strong><span>{label}</span></div>
        ))}
      </div>
      <section className="card">
        <SectionHead title="Contract renewal queue">
          <button type="button" className="btn btn-primary" disabled={busy} onClick={() => act(async () => { const r = await api('/renewals/prepare-due', {}); setNotice(r.created + ' due renewal cases prepared in Inbox'); })}>
            <CalendarClock aria-hidden="true" />Prepare due cases
          </button>
          <Pill tone="dashed">Historical simulation</Pill>
        </SectionHead>
        <p className="muted small legend">
          <Info className="inline-icon" aria-hidden="true" /> Open a client to see the recommended action
          (<Pill tone="orange-solid" className="pill-xs">ESCALATE</Pill> <Pill tone="navy" className="pill-xs">REMIND</Pill> <Pill tone="solid-blue" className="pill-xs">OFFER</Pill> <Pill tone="dashed" className="pill-xs">SCHEDULE</Pill>), its contact date and guarantee suggestions.
        </p>
        {loading ? <Skeleton lines={6} /> : renewals.length ? (
          <div className="table-wrap">
            <table className="table-stack">
              <thead><tr><th>Client</th><th>Product</th><th>Expiry</th><th>Days remaining</th><th>Payment status</th><th><span className="sr-only">Action</span></th></tr></thead>
              <tbody>
                {renewals.map(r => (
                  <tr key={r.id}>
                    <td data-label="Client"><button type="button" className="btn btn-link mono" onClick={() => act(() => openClient(r.client_id))}>{r.client_id}</button></td>
                    <td data-label="Product">{r.data.product}</td>
                    <td data-label="Expiry" className="nowrap">{r.data.expiry_date}</td>
                    <td data-label="Days remaining"><Days days={r.days_to_expiry} /></td>
                    <td data-label="Payment status">{fmt(r.data.payment_status) || '—'}</td>
                    <td className="cell-action"><button type="button" className="btn btn-secondary btn-sm" disabled={busy} onClick={() => act(() => createCase(r.client_id, 'Please review my renewal, payment status and any relevant additional guarantees.', 'Renewal review · ' + r.id))}>Review renewal</button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : <Empty icon={CalendarClock}>No contracts in the renewal queue for this demo date.</Empty>}
      </section>
    </div>
  );
}
