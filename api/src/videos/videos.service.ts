import { Injectable } from '@nestjs/common';
import { DatabaseService } from '../db/database.service.js';
import { v4 as uuidv4 } from 'uuid';

@Injectable()
export class VideosService {
  constructor(private readonly db: DatabaseService) {}

  async createVideoRecord(filename: string, fullpath: string) {
    const id = uuidv4();
    const sql = `INSERT INTO video (id, filename, path, status) VALUES ($1,$2,$3,'queued') RETURNING *`;
    const { rows } = await this.db.pool.query(sql, [id, filename, fullpath]);
    return rows[0];
  }

  async getStatus(id: string) {
    const { rows } = await this.db.pool.query('SELECT id, status FROM video WHERE id = $1', [id]);
    return rows[0];
  }
}