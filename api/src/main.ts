import { setGlobalDispatcher, Agent } from "undici";

import "dotenv/config";
import { NestFactory } from "@nestjs/core";
import { AppModule } from "./app.module.js";
import fs from "node:fs";

setGlobalDispatcher(new Agent({ headersTimeout: 0, bodyTimeout: 0 })); // без таймаутів

async function bootstrap() {
  const app = await NestFactory.create(AppModule, {
    cors: {
      origin: process.env.CORS_ORIGIN || "*",
      credentials: false,
    },
  });

  // Ensure storage dir exists
  const storageDir = process.env.API_STORAGE_DIR || "/data/videos";
  fs.mkdirSync(storageDir, { recursive: true });

  const port = Number(process.env.PORT || 3001);
  await app.listen(port, "0.0.0.0");
  // eslint-disable-next-line no-console
  console.log(`API listening on :${port}`);
}
bootstrap();
