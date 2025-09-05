"use client";
import useSWR from "swr";
import { useParams } from "next/navigation";
import { useState } from "react";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

const fetcher = (url: string) => fetch(url).then((r) => r.json());

export default function PersonPage() {
  const { id } = useParams<{ id: string }>();
  const { data, mutate } = useSWR(`${API}/persons/${id}`, fetcher);
  const [busy, setBusy] = useState(false);

  async function onUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const files = e.target.files;
    if (!files?.length) return;
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));
    setBusy(true);
    const res = await fetch(`${API}/persons/${id}/photos`, {
      method: "POST",
      body: fd,
    });
    setBusy(false);
    if (res.ok) mutate();
  }

  if (!data) return <div className="p-6">Завантаження…</div>;

  return (
    <div className="p-6 space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-semibold">{data.display_name}</h1>
          <div className="text-sm text-gray-500">
            Embeddings: {data.embeddings_count}
          </div>
        </div>
        <a className="text-blue-600" href={`/persons/${id}/edit`}>
          Редагувати
        </a>
      </div>

      <div className="border rounded-xl p-4">
        <div className="flex items-center gap-3">
          <input type="file" accept="image/*" multiple onChange={onUpload} />
          {busy && <span className="text-sm">Завантажую / обробляю…</span>}
        </div>
      </div>

      <div>
        <h2 className="text-lg font-medium mb-3">Фотографії / ембедінги</h2>
        {data.embeddings.length === 0 ? (
          <div className="text-gray-500">Ще немає фото</div>
        ) : (
          <div className="grid sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-4">
            {data.embeddings.map((e: any) => (
              <div key={e.id} className="border rounded-xl overflow-hidden">
                {e.image_path ? (
                  // Nest віддає /static/... → показуємо як є
                  <img
                    src={`/api-proxy/static${e.image_path.split("/data")[1]}`}
                    alt=""
                    className="w-full h-40 object-cover"
                  />
                ) : (
                  <div className="w-full h-40 bg-gray-100" />
                )}
                <div className="p-2 text-sm flex items-center justify-between">
                  <span>score: {e.det_score?.toFixed(2) ?? "-"}</span>
                  <span className="text-gray-400">
                    {new Date(e.created_at).toLocaleDateString()}
                  </span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
