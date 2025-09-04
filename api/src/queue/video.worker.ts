import {
  Injectable,
  Logger,
  OnModuleInit,
  OnModuleDestroy,
} from "@nestjs/common";
import { Worker, QueueEvents } from "bullmq";
import IORedis, { RedisOptions } from "ioredis";
import { VIDEO_QUEUE } from "./queue.constants.js";
import { VideosService } from "../videos/videos.service.js";

@Injectable()
export class VideoWorker implements OnModuleInit, OnModuleDestroy {
  private readonly log = new Logger(VideoWorker.name);
  private worker: Worker | null = null;
  private events: QueueEvents | null = null;
  private conn: IORedis | null = null; // тримаємо, щоб красиво закрити на destroy
  private eventsConn: IORedis | null = null; // окреме зʼєднання для QueueEvents

  constructor(private readonly videos: VideosService) {}

  async onModuleInit() {
    const url = process.env.REDIS_URL || "redis://localhost:6379";
    const prefix = process.env.QUEUE_PREFIX || "faceid";
    const concurrency = Number(process.env.QUEUE_CONCURRENCY || 1);

    // ВАЖЛИВО: вимоги BullMQ до блокуючих операцій
    const redisOpts: RedisOptions = {
      maxRetriesPerRequest: null,
      enableReadyCheck: false,
    };

    this.conn = new IORedis(url, redisOpts);
    this.worker = new Worker(
      VIDEO_QUEUE,
      async (job) => {
        const { videoId } = job.data as { videoId: string };
        this.log.log(`Job start id=${job.id} videoId=${videoId}`);

        const report = async (progress: number, stage?: string) => {
          try {
            await job.updateProgress(
              Math.max(0, Math.min(100, Math.floor(progress)))
            );
          } catch {}
          if (stage)
            this.log.debug(`Job ${job.id} stage=${stage} p=${progress}`);
        };

        try {
          await this.videos.processVideoById(videoId, report);
          this.log.log(`Job done id=${job.id} videoId=${videoId}`);
          return { ok: true };
        } catch (e: any) {
          this.log.error(
            `Job fail id=${job.id} videoId=${videoId}: ${e?.message}`
          );
          throw e;
        }
      },
      { connection: this.conn, concurrency, prefix }
    );

    // QueueEvents бажано на окремому коннекті
    this.eventsConn = new IORedis(url, redisOpts);
    this.events = new QueueEvents(VIDEO_QUEUE, {
      connection: this.eventsConn,
      prefix,
    });

    this.events.on("failed", ({ jobId, failedReason }) =>
      this.log.error(`Job failed id=${jobId} reason=${failedReason}`)
    );
    this.events.on("completed", ({ jobId }) =>
      this.log.log(`Job completed id=${jobId}`)
    );

    this.log.log(
      `Worker started queue=${VIDEO_QUEUE} concurrency=${concurrency}`
    );
  }

  async onModuleDestroy() {
    await this.worker?.close();
    await this.events?.close();
    if (this.conn) await this.conn.quit();
    if (this.eventsConn) await this.eventsConn.quit();
  }
}
