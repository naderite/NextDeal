import {
  AlertTriangle, ArrowUpRight, Ban, Check, CheckCircle2, Clock3, Hourglass, Loader2, Mail, Send, ShieldAlert, X,
} from 'lucide-react';

export const fmt = s => String(s || '').replaceAll('_', ' ');
export const cx = (...names) => names.filter(Boolean).join(' ');

/** Small rounded label. `tone`: neutral | blue | solid-blue | navy | orange | orange-outline | outline | dashed */
export function Pill({ children, tone = 'neutral', icon: Icon, className = '', title }) {
  return (
    <span className={cx('pill', 'pill-' + tone, className)} title={title}>
      {Icon && <Icon className="pill-icon" aria-hidden="true" />}
      <span>{children}</span>
    </span>
  );
}

// Every status gets its own tint plus an icon and its written name, so colour is never the only signal.
const STATUS = {
  received: { tone: 'neutral', icon: Mail },
  processing: { tone: 'blue', icon: Loader2, spin: true },
  awaiting_review: { tone: 'orange', icon: Clock3 },
  pending: { tone: 'orange', icon: Clock3, label: 'pending review' },
  approved: { tone: 'solid-blue', icon: Check },
  dispatched: { tone: 'navy', icon: Send },
  failed: { tone: 'orange-outline', icon: AlertTriangle },
  rejected: { tone: 'outline', icon: X },
  escalated: { tone: 'navy-outline', icon: ArrowUpRight },
  superseded: { tone: 'dashed', icon: Ban },
  accepted: { tone: 'blue', icon: CheckCircle2 },
  quarantined: { tone: 'orange', icon: ShieldAlert },
  confirmed: { tone: 'solid-blue', icon: Check },
  distinct: { tone: 'outline', icon: X },
  scheduled: { tone: 'dashed', icon: Hourglass },
};

export function StatusPill({ status, label }) {
  const s = STATUS[status] || { tone: 'neutral' };
  return (
    <span className={cx('pill', 'pill-' + s.tone, 'status-pill')}>
      {s.icon && <s.icon className={cx('pill-icon', s.spin && 'spin')} aria-hidden="true" />}
      <span>{label || s.label || fmt(status)}</span>
    </span>
  );
}

export function Empty({ icon: Icon, children, action }) {
  return (
    <div className="empty">
      {Icon && <span className="empty-icon" aria-hidden="true"><Icon /></span>}
      <p>{children}</p>
      {action}
    </div>
  );
}

export function Json({ data }) {
  return <pre className="json">{JSON.stringify(data, null, 2)}</pre>;
}

export function Skeleton({ lines = 3, className = '' }) {
  return (
    <div className={cx('skeleton-group', className)} aria-hidden="true">
      {Array.from({ length: lines }, (_, i) => <span key={i} className="skeleton" style={{ width: (92 - (i % 3) * 18) + '%' }} />)}
    </div>
  );
}

export function SkeletonRows({ rows = 4 }) {
  return (
    <div className="skeleton-rows" aria-hidden="true">
      {Array.from({ length: rows }, (_, i) => (
        <div className="skeleton-row" key={i}>
          <span className="skeleton skeleton-circle" />
          <span className="skeleton-row-text"><span className="skeleton" style={{ width: '70%' }} /><span className="skeleton" style={{ width: '45%' }} /></span>
        </div>
      ))}
    </div>
  );
}

/** Thin horizontal bar. `value` and `max` are numbers; `label` is visible text describing what the bar means. */
export function ScoreBar({ value, max = 1, tone = 'blue', label }) {
  const pct = Math.max(2, Math.min(100, (Number(value) || 0) / (max || 1) * 100));
  return (
    <div className="scorebar">
      <div className="scorebar-track" aria-hidden="true"><i className={'scorebar-fill fill-' + tone} style={{ width: pct + '%' }} /></div>
      {label && <span className="scorebar-label">{label}</span>}
    </div>
  );
}

export function SectionHead({ title, level = 2, eyebrow, children, id }) {
  const H = 'h' + level;
  return (
    <div className="section-head">
      <div className="section-head-text">
        {eyebrow && <p className="eyebrow">{eyebrow}</p>}
        <H id={id}>{title}</H>
      </div>
      {children && <div className="section-head-actions">{children}</div>}
    </div>
  );
}
