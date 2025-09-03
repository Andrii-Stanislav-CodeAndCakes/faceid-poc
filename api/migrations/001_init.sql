-- Enable pgvector (idempotent)
CREATE EXTENSION IF NOT EXISTS vector;

-- Persons
CREATE TABLE IF NOT EXISTS person (
  id UUID PRIMARY KEY,
  display_name TEXT NOT NULL,
  metadata JSONB DEFAULT '{}'::jsonb,
  consent BOOLEAN DEFAULT FALSE,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Face embeddings (512-dim, ArcFace compatible)
CREATE TABLE IF NOT EXISTS face_embedding (
  id UUID PRIMARY KEY,
  person_id UUID REFERENCES person(id) ON DELETE SET NULL,
  model TEXT NOT NULL,
  embedding VECTOR(512) NOT NULL,
  quality_score REAL,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Videos (local storage path)
CREATE TABLE IF NOT EXISTS video (
  id UUID PRIMARY KEY,
  filename TEXT NOT NULL,
  path TEXT NOT NULL,
  fps REAL,
  status TEXT CHECK (status IN ('queued','processing','done','failed')) DEFAULT 'queued',
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Detections (per frame/segment)
CREATE TABLE IF NOT EXISTS detection (
  id UUID PRIMARY KEY,
  video_id UUID REFERENCES video(id) ON DELETE CASCADE,
  t_ms INT NOT NULL,
  bbox JSONB NOT NULL,
  embedding_id UUID REFERENCES face_embedding(id),
  matched_person_id UUID REFERENCES person(id),
  match_confidence REAL,
  emotion TEXT,
  emotion_confidence REAL,
  action TEXT,
  action_confidence REAL,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Review tasks for unknowns/low-confidence
CREATE TABLE IF NOT EXISTS review_task (
  id UUID PRIMARY KEY,
  detection_id UUID REFERENCES detection(id) ON DELETE CASCADE,
  status TEXT CHECK (status IN ('open','resolved')) DEFAULT 'open',
  proposed_person_id UUID,
  created_at TIMESTAMPTZ DEFAULT now()
);

-- Basic indexes
CREATE INDEX IF NOT EXISTS idx_face_embedding_person ON face_embedding(person_id);
CREATE INDEX IF NOT EXISTS idx_detection_video ON detection(video_id);
CREATE INDEX IF NOT EXISTS idx_detection_person ON detection(matched_person_id);