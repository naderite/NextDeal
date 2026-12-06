import { AlertTriangle, CalendarDays, CheckCircle2, CircleDot, Loader2, MailCheck } from 'lucide-react';
import { api } from '../lib/api';
import { eyebrows, sectionIcons, sections, subtitles } from '../lib/sections';
import { cx } from './ui';

function Logo() {
  return (
    <svg className="logo" viewBox="0 0 36 36" aria-hidden="true">
      <rect width="36" height="36" rx="10" fill="#0F2A47" />
      <path d="M11 25V11l10 14V11" fill="none" stroke="#FFFFFF" strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="26.5" cy="11" r="2.6" fill="#2A78D6" />
    </svg>
  );
}

export function Sidebar({ tab, onNavigate, pending, health }) {
  const available = health?.ollama?.available;
  return (
    <aside className="sidebar">
      <div className="brand">
        <Logo />
        <div className="brand-text">
          <span className="brand-name">NextDeal</span>
          <span className="brand-sub">BH Assurance</span>
        </div>
      </div>
      <p className="nav-label">Advisor workspace</p>
      <nav className="nav" aria-label="Sections">
        {sections.map(s => {
          const Icon = sectionIcons[s];
          return (
            <button key={s} type="button" className={cx('nav-item', tab === s && 'active')} aria-current={tab === s ? 'page' : undefined} onClick={() => onNavigate(s)}>
              <Icon className="nav-icon" aria-hidden="true" />
              <span className="nav-text">{s}</span>
              {s === 'Inbox' && pending > 0 && <span className="nav-count" aria-hidden="true">{pending}</span>}
            </button>
          );
        })}
      </nav>
      <div className="sidebar-foot">
        <div className="model-status">
          <span className={cx('status-dot', available ? 'on' : health ? 'off' : 'wait')} aria-hidden="true" />
          <div>
            <strong>{available ? 'Local model connected' : 'Local model unavailable'}</strong>
            <span className="mono">{health?.ollama?.selected || 'Connecting to backend…'}</span>
          </div>
        </div>
        <div className="advisor">
          <span className="avatar" aria-hidden="true">AD</span>
          <div><strong>Advisor demo</strong><span>Local university workspace</span></div>
        </div>
      </div>
    </aside>
  );
}

export function PageHeader({ tab, health, act }) {
  const available = health?.ollama?.available;
  return (
    <header className="page-header">
      <div className="page-title">
        <p className="eyebrow">{eyebrows[tab]}</p>
        <h1>{tab}</h1>
        <p className="subtitle">{subtitles[tab]}</p>
      </div>
      <div className="header-pills">
        <label className="pill pill-neutral pill-input" htmlFor="clock">
          <CalendarDays className="pill-icon" aria-hidden="true" />
          <span>Demo date</span>
          <input id="clock" aria-label="Historical demo date" type="date" value={health?.demo_date || '2025-08-01'} onChange={e => act(() => api('/clock', { date: e.target.value }), 'Demo clock updated')} />
        </label>
        <span className={cx('pill', !health ? 'pill-neutral' : available ? 'pill-blue' : 'pill-orange-outline')} title={health?.ollama?.selected}>
          {!health ? <Loader2 className="pill-icon spin" aria-hidden="true" /> : available ? <CheckCircle2 className="pill-icon" aria-hidden="true" /> : <AlertTriangle className="pill-icon" aria-hidden="true" />}
          <span>{!health ? 'Connecting…' : available ? 'Model available' : 'Model unavailable'}</span>
        </span>
        <span className="pill pill-dashed"><MailCheck className="pill-icon" aria-hidden="true" /><span>Simulated communication</span></span>
      </div>
    </header>
  );
}

/** The single polite live region: success notices, friendly errors and the working indicator. */
export function LiveRegion({ error, notice, busy }) {
  return (
    <div role="status" aria-live="polite" className="live-region">
      {error && (
        <div className="banner banner-error">
          <AlertTriangle className="banner-icon" aria-hidden="true" />
          <div><strong>That did not work.</strong> <span>{error}</span></div>
        </div>
      )}
      {notice && (
        <div className="banner banner-success">
          <CheckCircle2 className="banner-icon" aria-hidden="true" />
          <div>{notice}</div>
        </div>
      )}
      {busy && (
        <div className="banner banner-working">
          <CircleDot className="banner-icon pulse" aria-hidden="true" />
          <div>Working locally… Please keep this window open.</div>
        </div>
      )}
    </div>
  );
}
