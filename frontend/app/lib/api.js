// Thin client for the FastAPI backend. Requests go to /api/* and are rewritten
// to http://127.0.0.1:8000 by next.config.mjs. Kept byte-for-byte equivalent to
// the original helper: GET when no body is given, JSON POST otherwise.
export async function api(path, body) {
  const r = await fetch('/api' + path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) {
    let detail; try { detail = (await r.json()).detail; } catch { detail = r.statusText; }
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return r.json();
}
