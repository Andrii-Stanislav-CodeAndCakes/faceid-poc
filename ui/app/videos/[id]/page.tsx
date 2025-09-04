"use client";
import { useEffect, useMemo, useState } from "react";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

type Video = {
  id: string;
  filename: string;
  status: string;
  stage?: string;
  progress?: number;
};
type Detection = {
  id: string;
  t_ms: number;
  bbox: [number, number, number, number];
  matched_person_id: string | null;
  match_confidence: number | null;
  emotion?: any;
  action?: any;
};

type Person = { id: string; display_name: string; embeddings_count: number };
type ReviewTask = {
  task_id: string;
  detection_id: string;
  video_id: string;
  t_ms: number;
  bbox: any;
  match_confidence: number | null;
  matched_person_id: string | null;
  embedding_id: string;
};

export default function VideoPage({ params }: { params: { id: string } }) {
  const { id } = params;

  const [video, setVideo] = useState<Video | null>(null);
  const [detections, setDetections] = useState<Detection[]>([]);
  const [persons, setPersons] = useState<Person[]>([]);
  const [tasks, setTasks] = useState<ReviewTask[]>([]);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    const [v, d] = await Promise.all([
      fetch(`${API}/videos/${id}`).then((r) => r.json()),
      fetch(`${API}/videos/${id}/detections`).then((r) => r.json()),
    ]);
    setVideo(v);
    setDetections(d || []);
    setLoading(false);
  };

  const loadPersons = async () => {
    const res = await fetch(`${API}/persons`);
    setPersons(await res.json());
  };

  const loadTasks = async () => {
    const res = await fetch(`${API}/review/tasks?status=open&videoId=${id}`);
    setTasks(await res.json());
  };

  useEffect(() => {
    load();
    loadPersons();
    loadTasks();
    const t1 = setInterval(load, 4000);
    const t2 = setInterval(loadTasks, 5000);
    return () => {
      clearInterval(t1);
      clearInterval(t2);
    };
  }, [id]);

  const total = detections.length;
  const known = detections.filter((d) => d.matched_person_id).length;
  const unknown = total - known;

  return (
    <div
      style={{
        padding: 24,
        maxWidth: 1200,
        margin: "0 auto",
        display: "grid",
        gap: 24,
      }}
    >
      <a href="/videos">← До списку</a>
      <h1>Відео {video?.filename || id}</h1>

      {video && (
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <StatusBadge status={video.status} stage={video.stage} />
          <ProgressBar value={video.progress ?? 0} />
          <span>{video.progress ?? 0}%</span>
        </div>
      )}

      <section>
        <h2>Підсумки</h2>
        {loading ? (
          <p>Завантаження…</p>
        ) : (
          <div style={{ display: "flex", gap: 24 }}>
            <Stat label="Всього детекцій" value={total} />
            <Stat label="Відомі" value={known} />
            <Stat label="Unknown" value={unknown} />
          </div>
        )}
      </section>

      <section>
        <h2>Unknowns (review)</h2>
        <UnknownsPanel
          tasks={tasks}
          persons={persons}
          onCreated={async (p) => {
            await loadPersons();
          }}
          onConfirmed={async () => {
            await Promise.all([load(), loadTasks()]);
          }}
        />
      </section>

      <section>
        <h2>Детекції</h2>
        <DetectionsTable rows={detections} persons={persons} />
      </section>
    </div>
  );
}

function DetectionsTable({
  rows,
  persons,
}: {
  rows: Detection[];
  persons: Person[];
}) {
  const byId = useMemo(
    () => new Map(persons.map((p) => [p.id, p.display_name])),
    [persons]
  );
  return (
    <div style={{ overflowX: "auto" }}>
      <table style={{ width: "100%", borderCollapse: "collapse" }}>
        <thead>
          <tr>
            <th style={th}>t</th>
            <th style={th}>Match</th>
            <th style={th}>Conf</th>
            <th style={th}>BBox</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => {
            const name = r.matched_person_id
              ? byId.get(r.matched_person_id) || r.matched_person_id
              : "unknown";
            return (
              <tr key={r.id}>
                <td style={td}>{formatTime(r.t_ms)}</td>
                <td style={td}>{name}</td>
                <td style={td}>
                  {r.match_confidence != null
                    ? (r.match_confidence as number).toFixed(2)
                    : "-"}
                </td>
                <td style={td}>
                  <code style={{ fontSize: 12 }}>{JSON.stringify(r.bbox)}</code>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function UnknownsPanel({
  tasks,
  persons,
  onCreated,
  onConfirmed,
}: {
  tasks: ReviewTask[];
  persons: Person[];
  onCreated?: (p: Person) => void;
  onConfirmed?: () => void;
}) {
  const [createName, setCreateName] = useState("");
  const [assign, setAssign] = useState<Record<string, string>>({}); // taskId -> personId
  const [busy, setBusy] = useState<Record<string, boolean>>({});

  const createPerson = async () => {
    const name = createName.trim();
    if (!name) return;
    const res = await fetch(`${API}/persons`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ display_name: name }),
    });
    const p = await res.json();
    setCreateName("");
    onCreated?.(p);
  };

  const confirm = async (taskId: string) => {
    const personId = assign[taskId];
    if (!personId) return;
    setBusy((b) => ({ ...b, [taskId]: true }));
    await fetch(`${API}/review/${taskId}/confirm`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ personId }),
    });
    setBusy((b) => ({ ...b, [taskId]: false }));
    onConfirmed?.();
  };

  if (!tasks.length) return <p>Немає відкритих задач.</p>;

  return (
    <div style={{ display: "grid", gap: 12 }}>
      <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
        <input
          placeholder="Нова персона: імʼя"
          value={createName}
          onChange={(e) => setCreateName(e.target.value)}
          style={input}
        />
        <button onClick={createPerson}>Створити</button>
      </div>

      <div style={{ display: "grid", gap: 8 }}>
        {tasks.map((t) => (
          <div key={t.task_id} style={card}>
            <div
              style={{
                display: "flex",
                gap: 12,
                alignItems: "center",
                justifyContent: "space-between",
              }}
            >
              <div>
                <div>
                  <strong>t:</strong> {formatTime(t.t_ms)} |{" "}
                  <strong>conf:</strong> {t.match_confidence?.toFixed(2) ?? "-"}
                </div>
                <div style={{ fontSize: 12, color: "#6b7280" }}>
                  <code>{t.detection_id.slice(0, 8)}</code>
                </div>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <select
                  value={assign[t.task_id] || ""}
                  onChange={(e) =>
                    setAssign((a) => ({ ...a, [t.task_id]: e.target.value }))
                  }
                >
                  <option value="">— Оберіть персону —</option>
                  {persons.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.display_name} ({p.embeddings_count})
                    </option>
                  ))}
                </select>
                <button
                  disabled={!assign[t.task_id] || busy[t.task_id]}
                  onClick={() => confirm(t.task_id)}
                >
                  {busy[t.task_id] ? "..." : "Підтвердити"}
                </button>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function StatusBadge({ status, stage }: { status?: string; stage?: string }) {
  if (!status) return null;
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

function ProgressBar({ value }: { value: number }) {
  return (
    <div
      style={{ width: 240, height: 10, background: "#eee", borderRadius: 999 }}
    >
      <div
        style={{
          width: `${Math.max(0, Math.min(100, value))}%`,
          height: 10,
          background: "#2563eb",
          borderRadius: 999,
        }}
      />
    </div>
  );
}

function Stat({ label, value }: { label: string; value: number | string }) {
  return (
    <div
      style={{
        padding: 12,
        border: "1px solid #eee",
        borderRadius: 12,
        minWidth: 160,
      }}
    >
      <div style={{ fontSize: 12, color: "#6b7280" }}>{label}</div>
      <div style={{ fontSize: 24, fontWeight: 700 }}>{value}</div>
    </div>
  );
}

function formatTime(ms: number) {
  if (!Number.isFinite(ms)) return "-";
  const s = Math.floor(ms / 1000);
  const m = Math.floor(s / 60);
  const r = s % 60;
  return `${m}:${String(r).padStart(2, "0")}`;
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
const input: React.CSSProperties = {
  border: "1px solid #ddd",
  borderRadius: 8,
  padding: "6px 10px",
};
const card: React.CSSProperties = {
  border: "1px solid #eee",
  borderRadius: 12,
  padding: 12,
};
