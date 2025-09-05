// app/persons/page.tsx
"use client";
import useSWR from "swr";
import Link from "next/link";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

const fetcher = (url: string) => fetch(url).then((r) => r.json());

export default function PersonsListPage() {
  const { data } = useSWR(`${API}/persons?limit=50&offset=0`, fetcher);

  return (
    <div className="p-6 space-y-4">
      <div className="flex items-center justify-between">
        <h1 className="text-2xl font-semibold">Персони</h1>
        <Link
          href="/persons/new"
          className="px-3 py-2 rounded-lg bg-black text-white"
        >
          Нова персона
        </Link>
      </div>

      {!data ? (
        <div>Завантаження…</div>
      ) : (
        <ul className="grid md:grid-cols-2 lg:grid-cols-3 gap-4">
          {data.items.map((p: any) => (
            <li key={p.id} className="p-4 border rounded-xl hover:shadow">
              <Link href={`/persons/${p.id}`}>
                <div className="text-lg font-medium">{p.display_name}</div>
                <div className="text-sm text-gray-500 mt-1">
                  Embeddings: {p.embeddings_count}
                </div>
              </Link>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
