import { Body, Controller, Get, Logger, Post } from "@nestjs/common";
import { DatabaseService } from "../db/database.service.js";
import { v4 as uuid } from "uuid";

@Controller("persons")
export class PersonsController {
  private readonly log = new Logger(PersonsController.name);
  constructor(private readonly db: DatabaseService) {}

  @Get()
  async list() {
    const { rows } = await this.db.pool.query(
      `SELECT p.id, p.display_name,
              COALESCE(COUNT(fe.id),0)::int AS embeddings_count
       FROM person p
       LEFT JOIN face_embedding fe ON fe.person_id = p.id
       GROUP BY p.id
       ORDER BY p.created_at DESC
       LIMIT 200`
    );
    return rows;
  }

  @Post()
  async create(@Body() body: { display_name: string }) {
    const name = (body?.display_name || "").trim();
    if (!name) throw new Error("display_name_required");
    const id = uuid();
    await this.db.pool.query(
      `INSERT INTO person (id, display_name) VALUES ($1,$2)`,
      [id, name]
    );
    this.log.log(`person:create id=${id} name="${name}"`);
    return { id, display_name: name };
  }
}
