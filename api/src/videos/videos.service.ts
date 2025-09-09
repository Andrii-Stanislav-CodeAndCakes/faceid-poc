import { Injectable, Logger } from "@nestjs/common";
import { DatabaseService } from "../db/database.service.js";
import { v4 as uuidv4 } from "uuid";
import { InferService } from "../infer/infer.service.js";

function toPgVector(arr: number[]): string {
  return "[" + arr.map((x) => Number(x).toFixed(6)).join(",") + "]";
}

type InferDetection = {
  t_ms: number;
  bbox: [number, number, number, number]; // НОРМАЛІЗОВАНІ [x, y, w, h]
  embedding: number[] | null;
  det_score?: number; // score від детектора облич
  emotion?: { label: string; confidence: number } | null;
  action?: { label: string; confidence: number } | null; // на майбутнє
};

type ProgressCb = (p: number, stage?: string) => Promise<void> | void;

@Injectable()
export class VideosService {
  private STRICT = Number(process.env.MATCH_STRICT || 0.55);
  private WEAK = Number(process.env.MATCH_WEAK || 0.45);
  private readonly log = new Logger(VideosService.name);

  constructor(
    private readonly db: DatabaseService,
    private readonly infer: InferService
  ) {}

  async createVideoRecord(filename: string, fullpath: string) {
    const id = uuidv4();
    const sql = `INSERT INTO video (id, filename, path, status) VALUES ($1,$2,$3,'queued') RETURNING *`;
    const { rows } = await this.db.pool.query(sql, [id, filename, fullpath]);
    this.log.log(`video:create id=${id} file=${filename} path=${fullpath}`);
    return rows[0];
  }

  async getByIdOrThrow(id: string) {
    const { rows } = await this.db.pool.query(
      "SELECT * FROM video WHERE id = $1",
      [id]
    );
    if (!rows[0]) throw new Error("video_not_found");
    return rows[0];
  }

  async setStageAndProgress(id: string, stage: string, progress: number) {
    await this.db.pool.query(
      "UPDATE video SET stage = $2, progress = $3 WHERE id = $1",
      [id, stage, Math.max(0, Math.min(100, Math.floor(progress)))]
    );
  }

  async getStatus(id: string) {
    const { rows } = await this.db.pool.query(
      "SELECT id, status, stage, progress FROM video WHERE id = $1",
      [id]
    );
    return rows[0];
  }

  async getDetections(video_id: string) {
    const { rows } = await this.db.pool.query(
      `SELECT
        id,
        t_ms::bigint                 AS t_ms,
        bbox::jsonb                  AS bbox,
        matched_person_id,
        (match_confidence)::float8   AS match_confidence,
        emotion,
        (emotion_confidence)::float8 AS emotion_confidence,
        action,
        (action_confidence)::float8  AS action_confidence
     FROM detection
     WHERE video_id = $1
     ORDER BY t_ms ASC
     LIMIT 1000`,
      [video_id]
    );
    return rows;
  }

  async processVideoById(id: string, report?: ProgressCb) {
    const t0 = Date.now();
    this.log.log(`process:start id=${id}`);

    const { rows: vrows } = await this.db.pool.query(
      "SELECT * FROM video WHERE id = $1",
      [id]
    );
    const video = vrows[0];
    if (!video) {
      this.log.warn(`process:video_not_found id=${id}`);
      throw new Error("video_not_found");
    }

    await this.db.pool.query("UPDATE video SET status = $2 WHERE id = $1", [
      id,
      "processing",
    ]);
    await this.setStageAndProgress(id, "infer", 5);
    report?.(5, "infer");

    try {
      this.log.log(`process:infer_call id=${id} path=${video.path}`);
      const out = await this.infer.inferVideo(video.path, 5);
      const detections = (out.detections ?? []) as InferDetection[];

      const total = detections.length;
      this.log.log(
        `process:infer_ok id=${id} frames=${
          out?.frames_processed ?? 0
        } detections=${total}`
      );

      await this.setStageAndProgress(id, "db_write", total ? 20 : 90);
      report?.(total ? 20 : 90, "db_write");

      let insEmb = 0,
        insDet = 0,
        insRev = 0;

      for (let i = 0; i < total; i++) {
        const det = detections[i];

        console.log("det: ", det);

        // 1) Підготуємо дані емоцій/дій
        const emotionLabel = det.emotion?.label ?? null;
        const emotionConf = det.emotion?.confidence ?? null;
        const actionLabel = det.action?.label ?? null; // поки буде null
        const actionConf = det.action?.confidence ?? null; // поки буде null

        // 2) Ембеддинг — пропускаємо детекції без ембеддингу (на всяк випадок)
        if (!det.embedding || det.embedding.length === 0) {
          this.log.warn(`process:skip_no_embedding t_ms=${det.t_ms}`);
          continue;
        }
        const embVec = toPgVector(det.embedding);

        // 3) Пошук найближчої відомої особи
        const { rows: krows } = await this.db.pool.query(
          // TODO: fix this
          `SELECT person_id, id as fe_id, (1 - (embedding <=> $1::vector)) AS cosine_sim
           FROM face_embedding
           WHERE person_id IS NOT NULL
           ORDER BY embedding <=> $1::vector
           LIMIT 1`,
          [embVec]
        );

        let matched_person_id: string | null = null;
        let match_conf = 0;
        if (krows[0]) {
          match_conf = Number(krows[0].cosine_sim);
          if (match_conf >= this.STRICT) matched_person_id = krows[0].person_id;
        }

        // 4) Запис у face_embedding (quality_score ← det_score, якщо є)
        const feId = uuidv4();
        await this.db.pool.query(
          `INSERT INTO face_embedding (id, person_id, model, embedding, quality_score)
           VALUES ($1, $2, $3, $4::vector, $5)`,
          [
            feId,
            matched_person_id,
            "arcface_512",
            embVec,
            det.det_score ?? null,
          ]
        );
        insEmb++;

        // 5) Запис у detection з емоціями/діями
        const detId = uuidv4();
        await this.db.pool.query(
          `INSERT INTO detection
           (id, video_id, t_ms, bbox, embedding_id,
              matched_person_id, match_confidence,
              emotion, emotion_confidence,
              action, action_confidence)
          VALUES
            ($1, $2, $3, $4::jsonb, $5,
              $6, $7::float8,
              $8, $9::float8,
              $10, $11::float8)`,
          [
            detId,
            id,
            det.t_ms,
            JSON.stringify(det.bbox),
            feId,
            matched_person_id,
            match_conf,
            emotionLabel,
            emotionConf,
            actionLabel,
            actionConf,
          ]
        );
        insDet++;

        // 6) review_task для слабких/невідомих збігів
        if (!matched_person_id || match_conf < this.STRICT) {
          await this.db.pool.query(
            `INSERT INTO review_task (id, detection_id, status)
             VALUES ($1, $2, 'open')`,
            [uuidv4(), detId]
          );
          insRev++;
        }

        // 7) прогрес
        if (i % 10 === 0 || i === total - 1) {
          const p = total ? 20 + Math.floor((75 * (i + 1)) / total) : 95;
          await this.setStageAndProgress(id, "db_write", p);
          report?.(p, "db_write");
        }
      }

      await this.db.pool.query("UPDATE video SET status = $2 WHERE id = $1", [
        id,
        "done",
      ]);
      await this.setStageAndProgress(id, "done", 100);
      report?.(100, "done");

      this.log.log(
        `process:done id=${id} emb_inserted=${insEmb} det_inserted=${insDet} review_open=${insRev} dur_ms=${
          Date.now() - t0
        }`
      );
    } catch (err: any) {
      await this.db.pool.query("UPDATE video SET status = $2 WHERE id = $1", [
        id,
        "failed",
      ]);
      await this.setStageAndProgress(id, "failed", 100);
      this.log.error(
        `process:fail id=${id} dur_ms=${Date.now() - t0} err=${err?.message}`,
        err?.stack
      );
      throw err;
    }
  }

  async listVideos(limit = 50) {
    const { rows } = await this.db.pool.query(
      `SELECT id, filename, status, stage, progress, created_at
       FROM video
       ORDER BY created_at DESC
       LIMIT $1`,
      [limit]
    );
    return rows;
  }
}
