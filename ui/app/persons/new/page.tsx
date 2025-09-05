"use client";
import { useState } from "react";
import { useRouter } from "next/navigation";

// @ts-ignore
const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:3001";

export default function NewPersonPage() {
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const router = useRouter();

  async function onSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!name.trim()) return;
    setBusy(true);
    const res = await fetch(`${API}/persons`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: name }),
    });
    const json = await res.json();
    setBusy(false);
    if (res.ok) router.push(`/persons/${json.id}`);
  }

  return (
    <div className="p-6 max-w-lg">
      <h1 className="text-2xl font-semibold mb-4">Нова персона</h1>
      <form onSubmit={onSubmit} className="space-y-4">
        <input
          className="w-full border rounded-lg p-3"
          placeholder="Ім’я"
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
        <button
          disabled={busy}
          className="px-4 py-2 rounded-lg bg-black text-white"
        >
          {busy ? "Створюю…" : "Створити"}
        </button>
      </form>
    </div>
  );
}
