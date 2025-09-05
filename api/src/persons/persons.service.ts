// src/persons/persons.service.ts
import { Injectable, BadRequestException } from "@nestjs/common";
import * as path from "path";
import * as fs from "fs/promises";
import fetch from "node-fetch";
import { v4 as uuidv4 } from "uuid";

import { toVectorLiteral } from "../utils/vector.js";

import { query } from "../db/types.js";

const DATA_DIR = process.env.DATA_DIR || "/data";

@Injectable()
export class PersonsService {
  async createPerson(display_name: string) {
    const rows = await query(
      `INSERT INTO person (id, display_name, created_at)
       VALUES (gen_random_uuid(), $1, NOW())
       RETURNING id, display_name, created_at`,
      [display_name]
    );
    return rows[0];
  }

  async listPersons(limit = 20, offset = 0) {
    const totalRows = await query<{ count: string }>(
      `SELECT COUNT(*)::int as count FROM person`
    );
    const items = await query(
      `SELECT p.id, p.display_name, p.created_at,
              COALESCE(e.cnt, 0) as embeddings_count
       FROM person p
       LEFT JOIN (
         SELECT person_id, COUNT(*)::int as cnt
         FROM face_embedding
         GROUP BY person_id
       ) e ON e.person_id = p.id
       ORDER BY p.created_at DESC
       LIMIT $1 OFFSET $2`,
      [limit, offset]
    );
    return { total: totalRows[0].count, items };
  }

  async getPerson(id: string) {
    const persons = await query(
      `SELECT id, display_name, created_at
       FROM person WHERE id = $1`,
      [id]
    );
    if (!persons[0]) throw new BadRequestException("Person not found");

    const embeddings = await query(
      `SELECT id, det_score, image_path, created_at
       FROM face_embedding
       WHERE person_id = $1
       ORDER BY created_at DESC`,
      [id]
    );

    return {
      ...persons[0],
      embeddings_count: embeddings.length,
      embeddings,
    };
  }

  async updatePerson(id: string, display_name?: string) {
    if (!display_name) return this.getPerson(id);
    const rows = await query(
      `UPDATE person SET display_name = $2
       WHERE id = $1
       RETURNING id, display_name, created_at`,
      [id, display_name]
    );
    return rows[0];
  }

  // --- Enrollment photos ---
  private async callInferImage(image_path: string) {
    const inferUrl = process.env.INFER_URL || "http://infer:8000";
    const resp = await fetch(`${inferUrl}/infer/image`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_path, return_embeddings: true }),
    });
    if (!resp.ok) {
      const text = await resp.text();
      throw new Error(`infer/image failed: ${resp.status} ${text}`);
    }
    return (await resp.json()) as {
      faces: {
        bbox: number[];
        det_score: number;
        embedding: number[] | null;
      }[];
    };
  }

  async addPhotos(personId: string, files: Express.Multer.File[]) {
    if (!files?.length) throw new BadRequestException("No files");

    const dir = path.join(DATA_DIR, "persons", personId);
    await fs.mkdir(dir, { recursive: true });

    const results: any[] = [];

    for (const f of files) {
      const ext = path.extname(f.originalname || "").toLowerCase() || ".jpg";
      const uid = uuidv4();
      const filePath = path.join(dir, `${uid}${ext}`);

      await fs.writeFile(filePath, f.buffer);

      // infer
      const { faces } = await this.callInferImage(filePath);
      if (!faces?.length) {
        results.push({
          file: path.basename(filePath),
          faces_found: 0,
          warning: "No faces detected",
        });
        continue;
      }

      // pick best by det_score
      const best = faces
        .filter((x) => Array.isArray(x.embedding) && x.embedding.length === 512)
        .sort((a, b) => (b.det_score ?? 0) - (a.det_score ?? 0))[0];

      if (!best) {
        results.push({
          file: path.basename(filePath),
          faces_found: faces.length,
          warning: "Faces detected but no valid embedding",
        });
        continue;
      }

      const embLiteral = toVectorLiteral(best.embedding!);
      const rows = await query(
        `INSERT INTO face_embedding
           (id, person_id, model, embedding, quality_score, det_score, image_path, created_at)
         VALUES (gen_random_uuid(), $1, 'insightface-buffalo_l', $2::vector(512), $3, $3, $4, NOW())
         RETURNING id`,
        [personId, embLiteral, best.det_score, filePath]
      );

      results.push({
        file: path.basename(filePath),
        faces_found: faces.length,
        embedding_id: rows[0].id,
        det_score: best.det_score,
        image_path: filePath,
      });
    }

    return { ok: true, results };
  }
}
