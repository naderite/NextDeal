'use client';

import { useEffect, useState } from 'react';
import { api } from './lib/api';
import { LiveRegion, PageHeader, Sidebar } from './components/Shell';
import Overview from './components/Overview';
import Clients from './components/Clients';
import Inbox from './components/Inbox';
import Renewals from './components/Renewals';
import Outbox from './components/Outbox';
import DataQuality from './components/DataQuality';
import Evaluation from './components/Evaluation';

// All application state, polling and API handlers live here, unchanged from the
// original single-file version. View components only render and call these.
export default function Home() {
  const [tab, setTab] = useState('Overview');
  const [health, setHealth] = useState(null), [metrics, setMetrics] = useState(null);
  const [clients, setClients] = useState([]), [cases, setCases] = useState([]), [renewals, setRenewals] = useState([]), [outbox, setOutbox] = useState([]);
  const [batches, setBatches] = useState([]), [duplicates, setDuplicates] = useState([]), [evaluation, setEvaluation] = useState(null);
  const [selectedClient, setSelectedClient] = useState(null), [reco, setReco] = useState(null), [renewal, setRenewal] = useState(null);
  const [selectedCase, setSelectedCase] = useState(null), [draftText, setDraftText] = useState(''), [reply, setReply] = useState('');
  const [query, setQuery] = useState(''), [kind, setKind] = useState(''), [busy, setBusy] = useState(false), [error, setError] = useState(''), [notice, setNotice] = useState('');
  const [newClient, setNewClient] = useState(''), [subject, setSubject] = useState('Insurance advice'), [message, setMessage] = useState('');
  const [reason, setReason] = useState(''), [report, setReport] = useState(''), [question, setQuestion] = useState(''), [sources, setSources] = useState(null);
  const [batchText, setBatchText] = useState(JSON.stringify([{ id: 'demo-1', kind: 'corporate', label: 'Example Trading', email: 'advisor@example.test' }], null, 2));
  const [pairText, setPairText] = useState(JSON.stringify({ left: { id: 'a', kind: 'corporate', label: 'Example Trading Ltd', email: 'contact@example.test' }, right: { id: 'b', kind: 'corporate', label: 'Example Trading', email: 'contact@example.test' } }, null, 2));
  const [pairResult, setPairResult] = useState(null);
  const [artifact, setArtifact] = useState(null);

  async function refresh() {
    const [h, m, c, ca, re, o, b, d, e] = await Promise.all([
      api('/health'), api('/metrics'), api('/clients?limit=1000'), api('/cases'), api('/renewals'), api('/outbox'), api('/pipeline'), api('/duplicates'), api('/evaluations'),
    ]);
    setArtifact(await api('/artifacts'));
    setHealth(h); setMetrics(m); setClients(c); setCases(ca); setRenewals(re); setOutbox(o); setBatches(b); setDuplicates(d); setEvaluation(e);
    if (!newClient && c.length) setNewClient(c[0].id);
  }
  async function act(fn, success = '') {
    setBusy(true); setError(''); setNotice('');
    try { await fn(); await refresh(); if (success) setNotice(success); }
    catch (e) { setError(e.message); }
    finally { setBusy(false); }
  }
  useEffect(() => { refresh().catch(e => setError(e.message)); }, []);
  useEffect(() => {
    if (!selectedCase || selectedCase.status !== 'processing') return;
    const id = setInterval(async () => {
      try {
        const c = await api('/cases/' + selectedCase.id); setSelectedCase(c);
        if (c.status !== 'processing') { setDraftText(c.drafts[0]?.body || ''); await refresh(); }
      } catch (e) { setError(e.message); }
    }, 2500);
    return () => clearInterval(id);
  }, [selectedCase?.id, selectedCase?.status]);
  async function openCase(id) {
    const c = await api('/cases/' + id); setSelectedCase(c); setDraftText(c.drafts[0]?.body || ''); setTab('Inbox'); setReason('');
  }
  async function openClient(id) {
    const c = await api('/clients/' + id); setSelectedClient(c); setTab('Clients');
    setReco(null); setRenewal(null);
    if (c.kind === 'corporate') setReco(await api('/clients/' + id + '/recommendations'));
    else setRenewal(await api('/clients/' + id + '/renewals'));
  }
  async function createCase(clientId, text, title) {
    const c = await api('/cases', { client_id: clientId, subject: title, message: text }); await openCase(c.id); setMessage('');
  }
  function navigate(s) { setTab(s); setError(''); setNotice(''); }

  const activeDraft = selectedCase?.drafts?.[0];
  const active = activeDraft && ['pending', 'approved'].includes(activeDraft.status);
  const filtered = clients.filter(c => (!kind || c.kind === kind) && (c.label + c.id + JSON.stringify(c.data)).toLowerCase().includes(query.toLowerCase()));
  const pending = cases.filter(c => c.status === 'awaiting_review').length;
  const loading = !health && !error;

  const ctx = {
    tab, setTab, health, metrics, clients, cases, renewals, outbox, batches, duplicates, evaluation,
    selectedClient, reco, renewal, selectedCase, draftText, setDraftText, reply, setReply,
    query, setQuery, kind, setKind, busy, setNotice, newClient, setNewClient, subject, setSubject, message, setMessage,
    reason, setReason, report, setReport, question, setQuestion, sources, setSources, batchText, setBatchText,
    pairText, setPairText, pairResult, setPairResult, artifact, setArtifact,
    act, openCase, openClient, createCase, activeDraft, active, filtered, pending, loading,
  };

  return (
    <div className="shell">
      <a className="skip-link" href="#main">Skip to content</a>
      <Sidebar tab={tab} onNavigate={navigate} pending={pending} health={health} />
      <main id="main" className={'main' + (tab === 'Inbox' ? ' main-wide' : '')} tabIndex={-1}>
        <div className="container">
          <PageHeader tab={tab} health={health} act={act} />
          <LiveRegion error={error} notice={notice} busy={busy} />
          {tab === 'Overview' && <Overview ctx={ctx} />}
          {tab === 'Clients' && <Clients ctx={ctx} />}
          {tab === 'Inbox' && <Inbox ctx={ctx} />}
          {tab === 'Renewals' && <Renewals ctx={ctx} />}
          {tab === 'Outbox' && <Outbox ctx={ctx} />}
          {tab === 'Data & quality' && <DataQuality ctx={ctx} />}
          {tab === 'Evaluation' && <Evaluation ctx={ctx} />}
          <footer className="footer">
            <span>NextDeal · BH Assurance university demonstration</span>
            <span>Local inference. Advisor approval. Traceable evidence.</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
