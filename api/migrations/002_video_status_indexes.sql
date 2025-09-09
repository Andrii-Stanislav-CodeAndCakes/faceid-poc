CREATE INDEX IF NOT EXISTS video_status_idx ON video(status);

ALTER TABLE video
  ADD COLUMN IF NOT EXISTS stage TEXT DEFAULT 'queued',
  ADD COLUMN IF NOT EXISTS progress INTEGER DEFAULT 0;

CREATE INDEX IF NOT EXISTS video_stage_idx ON video(stage);

ALTER TABLE face_embedding
  ALTER COLUMN embedding TYPE vector(512)
  USING embedding::vector(512);

CREATE INDEX IF NOT EXISTS idx_face_embedding_person_id ON face_embedding(person_id);
