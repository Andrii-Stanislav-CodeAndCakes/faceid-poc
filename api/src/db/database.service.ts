import { Injectable, OnModuleInit } from '@nestjs/common';
import { Pool } from 'pg';
import fs from 'node:fs';
import path from 'node:path';

@Injectable()
export class DatabaseService implements OnModuleInit {
  public pool: Pool;

  constructor() {
    const url = process.env.API_DATABASE_URL || 'postgres://postgres:postgres@db:5432/faceid';
    this.pool = new Pool({ connectionString: url });
  }

  async onModuleInit() {
    // Run idempotent SQL migration
    const file = path.join(process.cwd(), 'migrations', '001_init.sql');
    const sql = fs.readFileSync(file, 'utf8');
    await this.pool.query(sql);
  }
}