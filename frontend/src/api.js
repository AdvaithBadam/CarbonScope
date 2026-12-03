const base = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

export async function post(path, body, signal) {
  let response;
  try {
    response = await fetch(base + path, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body), signal });
  } catch {
    throw new Error('Could not reach the CarbonScope API. Check the backend connection and try again.');
  }
  if (response.ok && path === '/report.pdf') return response.blob();
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail) ? data.detail.map(x => x.msg || x).join(' ') : data.detail;
    const error = new Error(detail || 'The request failed. Please try again.');
    error.status = response.status;
    throw error;
  }
  return data;
}
export function sourceUrl(s) {
  return base + '/documents/' + encodeURIComponent(s.source_file) + '#page=' + s.page;
}
