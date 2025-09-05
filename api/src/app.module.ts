import { Module } from "@nestjs/common";
import { ServeStaticModule } from "@nestjs/serve-static";
import * as path from "path";

import { DatabaseService } from "./db/database.service.js";
import { VideosModule } from "./videos/videos.module.js";
import { QueueModule } from "./queue/queue.module.js";
import { ReviewModule } from "./review/review.module.js";
import { PersonsModule } from "./persons/persons.module.js";

const DATA_DIR = process.env.DATA_DIR || "/data";

@Module({
  imports: [
    ServeStaticModule.forRoot(
      {
        rootPath: path.resolve(process.env.API_PERSONS_DIR ?? "/data/persons"),
        serveRoot: "/static/persons",
        serveStaticOptions: {
          index: false,
          fallthrough: false,
          setHeaders(res) {
            res.setHeader(
              "Cache-Control",
              "public, max-age=31536000, immutable"
            );
          },
        },
      },
      {
        rootPath: path.resolve(process.env.API_STORAGE_DIR ?? "/data/videos"),
        serveRoot: "/static/videos",
        serveStaticOptions: { index: false, fallthrough: true },
      }
    ),
    VideosModule,
    QueueModule,
    ReviewModule,
    PersonsModule,
  ],
  controllers: [],
  providers: [DatabaseService],
})
export class AppModule {}
