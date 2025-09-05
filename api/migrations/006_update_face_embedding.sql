-- 20240904_add_face_embedding_image.sql
ALTER TABLE face_embedding
  ADD COLUMN image_path TEXT,
  ADD COLUMN det_score REAL;

CREATE INDEX IF NOT EXISTS idx_face_embedding_person_id ON face_embedding(person_id);
