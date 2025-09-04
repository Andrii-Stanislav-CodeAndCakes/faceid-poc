"use client";
import { useEffect, useState } from "react";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

type VideoRow = {
  id: string;
  filename: string;
  status: string;
  stage?: string | null;
  progress?: number | null;
  created_at?: string;
};

export default function VideosPage() {
  const [rows, setRows] = useState<VideoRow[]>([]);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    const res = await fetch(`${API}/videos`);
    const json = await res.json();
    setRows(json || []);
    setLoading(false);
  };

  useEffect(() => {
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, []);

  return (
    <div style={{ padding: 24, maxWidth: 960, margin: "0 auto" }}>
      <p style={{ marginTop: 16 }}>
        <a href="/">← Перейти на головну сторінку</a>
      </p>

      <h1>Відео</h1>
      {loading && <p>Завантаження…</p>}
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr>
            <th style={th}>ID</th>
            <th style={th}>Файл</th>
            <th style={th}>Статус</th>
            <th style={th}>Прогрес</th>
            <th style={th}>Дата</th>
            <th style={th}></th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.id}>
              <td style={tdMono}>{r.id.slice(0, 8)}</td>
              <td style={td}>{r.filename}</td>
              <td style={td}>
                <StatusBadge status={r.status} stage={r.stage || undefined} />
              </td>
              <td style={td}>{r.progress ?? 0}%</td>
              <td style={td}>
                {r.created_at ? new Date(r.created_at).toLocaleString() : "-"}
              </td>
              <td style={td}>
                <a href={`/videos/${r.id}`}>Відкрити</a>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function StatusBadge({ status, stage }: { status: string; stage?: string }) {
  const color =
    status === "done"
      ? "#16a34a"
      : status === "failed"
      ? "#dc2626"
      : status === "processing"
      ? "#2563eb"
      : "#6b7280";
  return (
    <span
      style={{
        background: color,
        color: "white",
        padding: "2px 8px",
        borderRadius: 8,
      }}
    >
      {status}
      {stage ? ` / ${stage}` : ""}
    </span>
  );
}

const th: React.CSSProperties = {
  textAlign: "left",
  borderBottom: "1px solid #eee",
  padding: 8,
  fontWeight: 600,
};
const td: React.CSSProperties = {
  borderBottom: "1px solid #f2f2f2",
  padding: 8,
};
const tdMono: React.CSSProperties = {
  ...td,
  fontFamily:
    "ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace",
};
