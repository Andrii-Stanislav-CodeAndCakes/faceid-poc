export function toVectorLiteral(arr: number[]): string {
  // Формат для pgvector: '[v1, v2, ...]'
  return `[${arr.join(",")}]`;
}
