'use client';
import { useState } from 'react';

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:3001';

export default function Page() {
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string>('');
  const [videoId, setVideoId] = useState<string>('');

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setStatus('Uploading...');
    const fd = new FormData();
    fd.append('file', file);
    const res = await fetch(`${API}/videos`, { method: 'POST', body: fd });
    const json = await res.json();
    if (json.id) {
      setVideoId(json.id);
      setStatus(`Uploaded. Video ID: ${json.id}`);
    } else {
      setStatus('Upload failed');
    }
  };

  return (
    <div>
      <form onSubmit={onSubmit} style={{ display: 'grid', gap: 12 }}>
        <input type="file" accept="video/mp4,video/*" onChange={(e) => setFile(e.target.files?.[0] || null)} />
        <button type="submit">Завантажити відео</button>
      </form>

      {videoId && (
        <div style={{ marginTop: 16 }}>
          <strong>Статус:</strong>{' '}
          <StatusPoller api={API} id={videoId} />
        </div>
      )}
      <p style={{ marginTop: 16 }}>{status}</p>
    </div>
  );
}

function StatusPoller({ api, id }: { api: string; id: string }) {
  const [status, setStatus] = useState<string>('queued');

  async function poll() {
    try {
      const res = await fetch(`${api}/videos/${id}/status`);
      const json = await res.json();
      if (json.status) setStatus(json.status);
    } catch (e) {
      // ignore
    }
  }

  // poor-man's polling
  useState(() => {
    const t = setInterval(poll, 2000);
    poll();
    return () => clearInterval(t);
  });

  return <span>{status}</span>;
}