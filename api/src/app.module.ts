import { Module } from "@nestjs/common";
import { DatabaseService } from "./db/database.service.js";
import { VideosModule } from "./videos/videos.module.js";
import { QueueModule } from "./queue/queue.module.js";

@Module({
  imports: [VideosModule, QueueModule],
  controllers: [],
  providers: [DatabaseService],
})
export class AppModule {}
