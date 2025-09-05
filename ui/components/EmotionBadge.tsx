// ui/app/components/EmotionBadge.tsx
export function EmotionBadge({
  label,
  conf,
}: {
  label?: string | null;
  conf?: number | null;
}) {
  if (!label) return null;
  const pct = conf ? Math.round(conf * 100) : undefined;
  return (
    <span className="ml-2 inline-flex items-center rounded-full px-2 py-0.5 text-xs bg-gray-100 border">
      {label}
      {pct !== undefined ? ` · ${pct}%` : ""}
    </span>
  );
}
