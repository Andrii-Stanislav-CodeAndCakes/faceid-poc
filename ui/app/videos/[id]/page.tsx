"use client";
import { useEffect, useMemo, useState, useRef } from "react";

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
  action?: string;
  action_confidence?: number | null;
  emotion?:
    | "neutral"
    | "happy"
    | "sad"
    | "surprise"
    | "fear"
    | "disgust"
    | "anger"
    | "contempt"
    | null;
  emotion_confidence?: number | null;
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
    setPersons((await res.json())?.items || []);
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

      <section>
        <h2>Превʼю</h2>
        <VideoWithBoxes
          src={`${API}/videos/${id}/stream`}
          detections={detections}
          persons={persons}
        />
      </section>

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

      {/* <section>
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
      </section> */}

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
  console.log("rows");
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

function VideoWithBoxes({
  src,
  detections,
  persons,
}: {
  src: string;
  detections: Array<{
    id: string;
    t_ms: number;
    bbox: [number, number, number, number];
    matched_person_id: string | null;
    match_confidence: number | null;
    emotion?:
      | "neutral"
      | "happy"
      | "sad"
      | "surprise"
      | "fear"
      | "disgust"
      | "anger"
      | "contempt"
      | null;
    emotion_confidence?: number | null;
    action?: string;
    action_confidence?: number | null;
  }>;
  persons: Array<{ id: string; display_name: string }>;
}) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  // Зручна мапа personId -> name
  const nameById = useMemo(
    () => new Map(persons.map((p) => [p.id, p.display_name])),
    [persons]
  );

  // Індекс детекцій по тайм-баферам (200ms)
  const bucketed = useMemo(() => {
    const buckets = new Map<number, typeof detections>();
    const w = 200; // мс
    for (const d of detections) {
      const k = Math.round(d.t_ms / w);
      const arr = buckets.get(k);
      if (arr) arr.push(d);
      else buckets.set(k, [d]);
    }
    return { buckets, windowMs: w };
  }, [detections]);

  // Актуалізація розмірів canvas під відео
  const fitCanvas = () => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const container = containerRef.current;
    if (!video || !canvas || !container) return;

    // Реальні пікселі DOM-елемента (відповідає тому, що бачить користувач)
    const rect = container.getBoundingClientRect();
    canvas.width = Math.floor(rect.width);
    canvas.height = Math.floor(
      (rect.width / video.videoWidth) * video.videoHeight || rect.height || 0
    );
  };

  const EMOJI: Record<NonNullable<Detection["emotion"]>, string> = {
    neutral: "😐",
    happy: "😊",
    sad: "😢",
    surprise: "😮",
    fear: "😨",
    disgust: "🤢",
    anger: "😠",
    contempt: "😏",
  };

  function emotionColors(e: NonNullable<Detection["emotion"]>): {
    bg: string;
    fg: string;
  } {
    const colors = {
      happy: { bg: "rgba(22,163,74,0.95)", fg: "#fff" },
      sad: { bg: "rgba(37,99,235,0.95)", fg: "#fff" },
      surprise: { bg: "rgba(168,85,247,0.95)", fg: "#fff" },
      fear: { bg: "rgba(79,70,229,0.95)", fg: "#fff" },
      disgust: { bg: "rgba(16,185,129,0.95)", fg: "#fff" },
      anger: { bg: "rgba(220,38,38,0.95)", fg: "#fff" },
      contempt: { bg: "rgba(234,179,8,0.95)", fg: "#111" },
      neutral: { bg: "rgba(107,114,128,0.95)", fg: "#fff" },
    };

    return colors[e] ?? colors.neutral;
  }

  function roundRect(
    ctx: CanvasRenderingContext2D,
    x: number,
    y: number,
    w: number,
    h: number,
    r: number
  ) {
    const rr = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + rr, y);
    ctx.arcTo(x + w, y, x + w, y + h, rr);
    ctx.arcTo(x + w, y + h, x, y + h, rr);
    ctx.arcTo(x, y + h, x, y, rr);
    ctx.arcTo(x, y, x + w, y, rr);
    ctx.closePath();
  }

  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    let raf = 0;
    const canvas = canvasRef.current!;
    const ctx = canvas.getContext("2d")!;

    const draw = () => {
      const v = videoRef.current!;
      const c = canvasRef.current!;
      const w = c.width,
        h = c.height;

      // Очистити
      ctx.clearRect(0, 0, w, h);

      if (v.readyState < 2) {
        raf = requestAnimationFrame(draw);
        return;
      }

      // Вибираємо детеки близькі за часом
      const nowMs = (v.currentTime || 0) * 1000;
      const k = Math.round(nowMs / bucketed.windowMs);

      const current: typeof detections = (bucketed.buckets.get(k) || [])
        .concat(bucketed.buckets.get(k - 1) || [])
        .concat(bucketed.buckets.get(k + 1) || [])
        // Відфільтруємо далі 160мс
        .filter((d) => Math.abs(d.t_ms - nowMs) <= 160);

      // Малюємо
      ctx.lineWidth = 2;
      ctx.font =
        "12px ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif";
      ctx.textBaseline = "top";

      for (const det of current) {
        const [a, b, c, d_] = det.bbox as [number, number, number, number];

        // Розміри canvas
        const cw = w,
          ch = h;

        // Евристика формату bbox
        const looksNormalized = [a, b, c, d_].every((v) => Math.abs(v) <= 1.5);

        let x: number, y: number, ww: number, hh: number;

        if (!looksNormalized) {
          continue;
        }

        // Нормалізовані [x, y, w, h] у частках
        x = a * cw;
        y = b * ch;
        ww = c * cw;
        hh = d_ * ch;

        // Clamp у межі canvas (бокси можуть виходити за 0..1)
        x = Math.max(-ww, Math.min(x, cw));
        y = Math.max(-hh, Math.min(y, ch));
        ww = Math.max(1, Math.min(ww, cw - Math.max(0, x)));
        hh = Math.max(1, Math.min(hh, ch - Math.max(0, y)));

        // Рамка
        ctx.strokeStyle = det.matched_person_id
          ? "rgba(37,99,235,0.95)"
          : "rgba(220,38,38,0.95)";
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, ww, hh);

        // Підпис
        const label = det.matched_person_id
          ? `${nameById.get(det.matched_person_id) || "person"} ${(
              det.match_confidence ?? 0
            ).toFixed(2)}`
          : `unknown ${(det.match_confidence ?? 0).toFixed(2)}`;

        const padX = 4,
          padY = 2;
        const textW = ctx.measureText(label).width;
        const boxW = textW + padX * 2;
        const boxH = 16 + padY * 2;
        const lx = Math.max(0, Math.min(x, cw - boxW));
        const ly = Math.max(0, y - boxH - 2);

        ctx.fillStyle = det.matched_person_id
          ? "rgba(37,99,235,0.95)"
          : "rgba(220,38,38,0.95)";
        ctx.fillRect(lx, ly, boxW, boxH);
        ctx.fillStyle = "white";
        ctx.fillText(label, lx + padX, ly + padY);
        if (det.emotion) {
          const e = det.emotion as NonNullable<Detection["emotion"]>;
          const conf = det.emotion_confidence ?? null;
          const emoji = EMOJI[e] || "";
          const text =
            conf != null
              ? `${emoji} ${e} ${(conf as number).toFixed(2)}`
              : `${emoji} ${e}`;

          // розмір тексту
          const padX2 = 6;
          const padY2 = 3;
          const textW2 = ctx.measureText(text).width;
          const chipW = Math.ceil(textW2 + padX2 * 2);
          const chipH = 18;

          // позиція: правий верхній кут bbox
          const cx = Math.max(0, Math.min(x + ww - chipW, w - chipW));
          const cy = Math.max(0, Math.min(y, h - chipH));

          const { bg, fg } = emotionColors(e);

          ctx.save();
          roundRect(ctx, cx, cy, chipW, chipH, 6);
          ctx.fillStyle = bg;
          ctx.fill();
          ctx.fillStyle = fg;
          ctx.fillText(text, cx + padX2, cy + padY2);
          ctx.restore();
        }

        if (det.action) {
          const actionText = `${det.action} ${det.action_confidence?.toFixed(
            2
          )}`;

          // розмір тексту
          const padX2 = 6;
          const padY2 = 3;

          const chipH = 18;
          const textW2 = ctx.measureText(actionText).width;
          const chipW = Math.ceil(textW2 + padX2 * 2);

          // позиція: правий нижній кут bbox
          const cx = Math.max(0, Math.min(x + ww - chipW, w - chipW));
          const cy = Math.max(0, Math.min(y + hh, h - chipH));

          ctx?.fillText(actionText, cx + padX2, cy + padY2);
        }
      }

      raf = requestAnimationFrame(draw);
    };

    const onLoaded = () => {
      fitCanvas();
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    };

    const onResize = () => fitCanvas();

    video.addEventListener("loadedmetadata", onLoaded);
    window.addEventListener("resize", onResize);

    // Якщо метадані вже є (перезавантаження сторінки)
    if (video.readyState >= 1) onLoaded();

    return () => {
      cancelAnimationFrame(raf);
      video.removeEventListener("loadedmetadata", onLoaded);
      window.removeEventListener("resize", onResize);
    };
  }, [bucketed, persons]);

  return (
    <div
      ref={containerRef}
      style={{ position: "relative", width: "100%", maxWidth: 960 }}
    >
      <video
        ref={videoRef}
        src={src}
        controls
        style={{
          display: "block",
          width: "100%",
          height: "auto",
          borderRadius: 8,
          background: "#000",
        }}
        playsInline
      />
      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          pointerEvents: "none",
        }}
      />
    </div>
  );
}
