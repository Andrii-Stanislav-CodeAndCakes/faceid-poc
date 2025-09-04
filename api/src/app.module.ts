import { Module } from "@nestjs/common";
import { DatabaseService } from "./db/database.service.js";
import { VideosModule } from "./videos/videos.module.js";
import { QueueModule } from "./queue/queue.module.js";
import { ReviewModule } from "./review/review.module.js";
import { PersonsModule } from "./persons/persons.module.js";

@Module({
  imports: [VideosModule, QueueModule, ReviewModule, PersonsModule],
  controllers: [],
  providers: [DatabaseService],
})
export class AppModule {}
