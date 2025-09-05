"use client";
import { useParams, useRouter } from "next/navigation";
import useSWR from "swr";
import { useState } from "react";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

const fetcher = (u: string) => fetch(u).then((r) => r.json());

export default function PersonEditPage() {
  const { id } = useParams<{ id: string }>();
  const { data } = useSWR(`/api/persons/${id}`, fetcher);
  const [name, setName] = useState("");
  const router = useRouter();

  if (!data) return <div className="p-6">Завантаження…</div>;

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    const res = await fetch(`${API}/persons/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: name || data.display_name }),
    });
    if (res.ok) router.push(`/persons/${id}`);
  }

  return (
    <div className="p-6 max-w-lg">
      <h1 className="text-2xl font-semibold mb-4">Редагування</h1>
      <form onSubmit={onSubmit} className="space-y-4">
        <input
          className="w-full border rounded-lg p-3"
          defaultValue={data.display_name}
          onChange={(e) => setName(e.target.value)}
        />
        <button className="px-4 py-2 rounded-lg bg-black text-white">
          Зберегти
        </button>
      </form>
    </div>
  );
}
