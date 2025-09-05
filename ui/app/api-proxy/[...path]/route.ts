export const runtime = "nodejs";

export async function GET(req: Request, ctx: { params: { path: string[] } }) {
  const base =
    (process.env.API_INTERNAL_URL ?? "").replace(/\/$/, "") ||
    (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:3001").replace(
      /\/$/,
      ""
    );

  const path = ctx.params.path.join("/");
  const url = `${base}/${path}${new URL(req.url).search}`;

  // Проксі важливих хедерів (відео/зображення/кеш)
  const fwd = new Headers();
  const incoming = new Headers(req.headers);
  for (const h of [
    "range",
    "accept",
    "accept-encoding",
    "if-none-match",
    "if-modified-since",
  ]) {
    const v = incoming.get(h);
    if (v) fwd.set(h, v);
  }

  const res = await fetch(url, {
    method: "GET",
    headers: fwd,
    redirect: "manual",
  });

  // Стрімимо тіло як є (важливо для Range)
  const outHeaders = new Headers(res.headers);
  return new Response(res.body, {
    status: res.status,
    statusText: res.statusText,
    headers: outHeaders,
  });
}
