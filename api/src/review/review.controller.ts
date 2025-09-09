import {
  Body,
  Controller,
  Get,
  Logger,
  Param,
  Post,
  Query,
} from "@nestjs/common";
import { DatabaseService } from "../db/database.service.js";

@Controller("review")
export class ReviewController {
  private readonly log = new Logger(ReviewController.name);
  constructor(private readonly db: DatabaseService) {}

  // Відкрита черга по відео
  @Get("tasks")
  async tasks(
    @Query("videoId") video_id?: string,
    @Query("status") status = "open"
  ) {
    const q = [];
    const p: any[] = [];
    if (video_id) {
      p.push(video_id);
      q.push(`d.video_id = $${p.length}`);
    }
    if (status) {
      p.push(status);
      q.push(`rt.status = $${p.length}`);
    }
    const where = q.length ? `WHERE ${q.join(" AND ")}` : "";
    const { rows } = await this.db.pool.query(
      `SELECT rt.id AS task_id,
              d.id AS detection_id,
              d.video_id,
              d.t_ms,
              d.bbox,
              d.match_confidence,
              d.matched_person_id,
              d.embedding_id
       FROM review_task rt
       JOIN detection d ON d.id = rt.detection_id
       ${where}
       ORDER BY d.t_ms ASC
       LIMIT 200`,
      p
    );
    return rows;
  }

  // Підтвердити: прив'язати embedding -> person, оновити detection, закрити задачу
  @Post(":taskId/confirm")
  async confirm(
    @Param("taskId") taskId: string,
    @Body() body: { personId: string }
  ) {
    const personId = body?.personId;
    if (!personId) throw new Error("personId_required");

    const { rows } = await this.db.pool.query(
      `SELECT d.embedding_id, d.id AS detection_id
       FROM review_task rt
       JOIN detection d ON d.id = rt.detection_id
       WHERE rt.id = $1 AND rt.status = 'open'`,
      [taskId]
    );
    const row = rows[0];
    if (!row) throw new Error("task_not_found_or_closed");

    await this.db.pool.query("BEGIN");
    try {
      await this.db.pool.query(
        `UPDATE face_embedding SET person_id = $2 WHERE id = $1`,
        [row.embedding_id, personId]
      );
      await this.db.pool.query(
        `UPDATE detection SET matched_person_id = $2 WHERE id = $1`,
        [row.detection_id, personId]
      );
      await this.db.pool.query(
        `UPDATE review_task SET status = 'closed' WHERE id = $1`,
        [taskId]
      );
      await this.db.pool.query("COMMIT");
    } catch (e) {
      await this.db.pool.query("ROLLBACK");
      throw e;
    }

    this.log.log(`review:confirm task=${taskId} person=${personId}`);
    return { ok: true };
  }
}
