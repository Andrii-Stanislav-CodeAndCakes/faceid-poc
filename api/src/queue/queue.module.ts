import { Module, Global } from "@nestjs/common";
import { VideoQueue } from "./video.queue.js";
import { VideoWorker } from "./video.worker.js";
import { VideosModule } from "../videos/videos.module.js";

@Global()
@Module({
  imports: [VideosModule],
  providers: [VideoQueue, VideoWorker],
  exports: [VideoQueue],
})
export class QueueModule {}
