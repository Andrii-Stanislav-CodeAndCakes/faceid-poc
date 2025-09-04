-- якщо часто фільтруватимемо по bbox/JSON полях
CREATE INDEX IF NOT EXISTS detection_bbox_gin ON detection USING GIN (bbox);
