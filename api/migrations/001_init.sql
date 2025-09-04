-- базова схема + pgvector
CREATE EXTENSION IF NOT EXISTS vector;

-- довідник людей
CREATE TABLE IF NOT EXISTS person (
  id UUID PRIMARY KEY,
  name TEXT NOT NULL,
  note TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- відео
CREATE TABLE IF NOT EXISTS video (
  id UUID PRIMARY KEY,
  filename TEXT NOT NULL,
  path TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'queued',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ембедінги облич (512-d)
CREATE TABLE IF NOT EXISTS face_embedding (
  id UUID PRIMARY KEY,
  person_id UUID NULL REFERENCES person(id) ON DELETE SET NULL,
  model TEXT NOT NULL,
  embedding VECTOR(512) NOT NULL,
  quality_score REAL NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- детекції у відео
CREATE TABLE IF NOT EXISTS detection (
  id UUID PRIMARY KEY,
  video_id UUID NOT NULL REFERENCES video(id) ON DELETE CASCADE,
  t_ms INTEGER NOT NULL,                       -- мс від початку відео
  bbox JSONB NOT NULL,                         -- [x,y,w,h] у нормалізованих координатах
  embedding_id UUID NOT NULL REFERENCES face_embedding(id) ON DELETE CASCADE,
  matched_person_id UUID NULL REFERENCES person(id) ON DELETE SET NULL,
  match_confidence REAL NULL,
  emotion TEXT NULL,
  action TEXT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- завдання на ручну розмітку (якщо невпевненість)
CREATE TABLE IF NOT EXISTS review_task (
  id UUID PRIMARY KEY,
  detection_id UUID NOT NULL REFERENCES detection(id) ON DELETE CASCADE,
  status TEXT NOT NULL DEFAULT 'open',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- корисні індекси
CREATE INDEX IF NOT EXISTS idx_detection_video ON detection(video_id);
CREATE INDEX IF NOT EXISTS idx_detection_time ON detection(video_id, t_ms);
CREATE INDEX IF NOT EXISTS idx_face_person ON face_embedding(person_id);
