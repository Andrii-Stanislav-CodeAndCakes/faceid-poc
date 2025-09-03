export type Queryable = {
    query: (text: string, params?: any[]) => Promise<{ rows: any[] }>
  }