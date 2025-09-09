import { Injectable, OnModuleInit } from "@nestjs/common";
import { Pool } from "pg";
import fs from "node:fs";
import path from "node:path";

@Injectable()
export class DatabaseService implements OnModuleInit {
  public pool: Pool;

  constructor() {
    const url =
      process.env.API_DATABASE_URL ||
      "postgres://postgres:postgres@db:5432/faceid";
    this.pool = new Pool({ connectionString: url });
  }

  async onModuleInit() {
    // Run SQL migrations
    const filenames = ["001_init.sql", "002_video_status_indexes.sql"];

    for (const filename of filenames) {
      const file = path.join(process.cwd(), "migrations", filename);
      const sql = fs.readFileSync(file, "utf8");
      await this.pool.query(sql);
      console.log(`Applied migration ${filename}`);
    }
  }
}
