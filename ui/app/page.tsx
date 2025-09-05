"use client";
import { useEffect, useState } from "react";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export default function Page() {
  const [file, setFile] = useState<File | null>(null);
  const [videoId, setVideoId] = useState<string>("");
  const [status, setStatus] = useState<string>("");

  const onSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!file) return;
    setStatus("Завантаження...");
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${API}/videos`, { method: "POST", body: fd });
    const json = await res.json();
    if (json.id) {
      setVideoId(json.id);
      setStatus("Файл завантажено. Запускаю обробку…");
      await fetch(`${API}/videos/${json.id}/process`, { method: "POST" });
    } else {
      setStatus("Помилка завантаження");
    }
  };

  return (
    <div>
      <p style={{ marginTop: 16 }}>
        <a href="/videos">Перейти до списку відео →</a>
      </p>

      <form onSubmit={onSubmit} style={{ display: "grid", gap: 12 }}>
        <input
          type="file"
          accept="video/mp4,video/*"
          onChange={(e) => setFile(e.target.files?.[0] || null)}
        />
        <button type="submit">Завантажити відео</button>
      </form>

      {videoId && (
        <div style={{ marginTop: 16 }}>
          <strong>Статус:</strong>{" "}
          <StatusPoller api={API} id={videoId} onStatus={(s) => setStatus(s)} />
        </div>
      )}

      <p style={{ marginTop: 12 }}>{status}</p>
    </div>
  );
}

function StatusPoller({
  api,
  id,
  onStatus,
}: {
  api: string;
  id: string;
  onStatus?: (s: string) => void;
}) {
  const [statusStr, setStatusStr] = useState<string>("queued");

  useEffect(() => {
    let killed = false;
    let timer: any;

    const render = (json: any) => {
      const s = json?.status || "unknown";
      const stage = json?.stage ? ` / ${json.stage}` : "";
      const p =
        typeof json?.progress === "number"
          ? ` — ${Math.max(0, Math.min(100, Math.floor(json.progress)))}%`
          : "";
      return `${s}${stage}${p}`;
    };

    const tick = async () => {
      try {
        const res = await fetch(`${api}/videos/${id}/status`, {
          cache: "no-store",
        });
        const json = await res.json();
        if (!killed && !json?.error) {
          const s = render(json);
          setStatusStr(s);
          onStatus?.(s);
          if (json.status === "done" || json.status === "failed") {
            clearInterval(timer);
          }

          if (json.status === "done") {
            window.location.href = `/videos/${id}`;
          }
        }
      } catch {
        // ігноруємо разові помилки мережі, поллер продовжить
      }
    };

    timer = setInterval(tick, 2000);
    tick();

    return () => {
      killed = true;
      clearInterval(timer);
    };
  }, [api, id, onStatus]);

  return <span>{statusStr}</span>;
}
