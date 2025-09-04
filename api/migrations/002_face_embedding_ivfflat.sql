-- векторний індекс для швидкого пошуку cosine
-- (працює швидше після ANALYZE і коли даних вже небагато)
CREATE INDEX IF NOT EXISTS face_embedding_embedding_ivfflat
ON face_embedding
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

ANALYZE face_embedding;
