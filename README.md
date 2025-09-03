# FaceID PoC — Skeleton

Stack: Next.js (UI) + NestJS (API) + FastAPI (AI stub) + Postgres+pgvector

## Quickstart

```bash
git clone <this>
cd faceid-poc
cp .env.example .env
docker compose up -d --build
```

Open UI: http://localhost:3000
API health: http://localhost:3001/healthz
Infer health: http://localhost:8000/healthz

## Dev notes
- Uploaded videos stored in a Docker volume at `/data/videos` (mounted into the API container).
- DB schema auto-initializes on API startup from `api/migrations/001_init.sql`.
- CORS origin defaults to `http://localhost:3000` (override via `CORS_ORIGIN`).