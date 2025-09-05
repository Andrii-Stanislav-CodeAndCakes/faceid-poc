import { Pool } from "pg";

export const pool = new Pool({
  connectionString:
    process.env.API_DATABASE_URL ||
    "postgres://postgres:postgres@db:5432/faceid",
});

export async function query<T = any>(
  sql: string,
  params?: any[]
): Promise<T[]> {
  const { rows } = await pool.query(sql, params);
  return rows as T[];
}

export type Queryable = {
  query: (text: string, params?: any[]) => Promise<{ rows: any[] }>;
};
