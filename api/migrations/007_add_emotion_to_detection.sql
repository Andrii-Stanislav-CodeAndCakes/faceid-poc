ALTER TABLE detection
  ADD COLUMN emotion TEXT NULL,
  ADD COLUMN emotion_confidence REAL NULL,
  ADD COLUMN action TEXT NULL,
  ADD COLUMN action_confidence REAL NULL;
