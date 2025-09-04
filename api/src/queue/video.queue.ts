import { Injectable, Logger, OnModuleDestroy } from "@nestjs/common";
import { Queue } from "bullmq";
import IORedis, { RedisOptions } from "ioredis";
import { VIDEO_QUEUE } from "./queue.constants.js";

@Injectable()
export class VideoQueue implements OnModuleDestroy {
  private readonly log = new Logger(VideoQueue.name);
  private conn: IORedis;
  private queue: Queue;

  constructor() {
    const url = process.env.REDIS_URL || "redis://localhost:6379";
    const prefix = process.env.QUEUE_PREFIX || "faceid";

    // ВАЖЛИВО для BullMQ: maxRetriesPerRequest має бути null (і бажано вимкнути readyCheck)
    const redisOpts: RedisOptions = {
      maxRetriesPerRequest: null,
      enableReadyCheck: false,
    };

    this.conn = new IORedis(url, redisOpts);
    this.queue = new Queue(VIDEO_QUEUE, { connection: this.conn, prefix });

    this.log.log(`Queue ready name=${VIDEO_QUEUE} prefix=${prefix} url=${url}`);
  }

  async addProcessJob(videoId: string) {
    // const timeout = Number(process.env.JOB_TIMEOUT_MS || 900000);
    const job = await this.queue.add(
      "process_video",
      { videoId },
      {
        removeOnComplete: 100,
        removeOnFail: 100,
        attempts: 1,
        // timeout,
      }
    );
    this.log.log(`Enqueued job id=${job.id} videoId=${videoId}`);
    return job;
  }

  async onModuleDestroy() {
    await this.queue.close();
    await this.conn.quit();
  }
}
