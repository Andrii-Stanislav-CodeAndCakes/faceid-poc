import {
  Controller,
  Get,
  HttpCode,
  Param,
  Post,
  UploadedFile,
  UseInterceptors,
  Header,
} from "@nestjs/common";
import { Query, Req, Res } from "@nestjs/common";
import type { Request, Response } from "express";
import fs from "node:fs";
import fsp from "node:fs/promises";

import { FileInterceptor } from "@nestjs/platform-express";
import { diskStorage } from "multer";
import { v4 as uuidv4 } from "uuid";
import path from "node:path";
import { VideosService } from "./videos.service.js";
import { VideoQueue } from "../queue/video.queue.js";

const storageDir = process.env.API_STORAGE_DIR || "/data/videos";

@Controller("videos")
export class VideosController {
  constructor(
    private readonly videos: VideosService,
    private readonly vqueue: VideoQueue
  ) {}

  @Post()
  @UseInterceptors(
    FileInterceptor("file", {
      storage: diskStorage({
        destination: (_req, _file, cb) => cb(null, storageDir),
        filename: (_req, file, cb) => {
          const id = uuidv4();
          const ext = path.extname(file.originalname || ".mp4") || ".mp4";
          cb(null, `${id}${ext}`);
        },
      }),
      limits: { fileSize: 1024 * 1024 * 1024 },
    })
  )
  async upload(@UploadedFile() file: Express.Multer.File) {
    const rec = await this.videos.createVideoRecord(
      file.filename,
      path.join(storageDir, file.filename)
    );
    return { id: rec.id, status: rec.status };
  }

  @Post(":id/process")
  @HttpCode(202)
  async process(@Param("id") id: string) {
    const v = await this.videos.getByIdOrThrow(id);
    await this.videos.setStageAndProgress(id, "queued", 0);
    const job = await this.vqueue.addProcessJob(id);
    return { accepted: true, jobId: job.id };
  }

  @Get(":id/status")
  @Header("Cache-Control", "no-store") // <— щоб браузер точно не кешував
  async status(@Param("id") id: string) {
    const rec = await this.videos.getStatus(id);
    return rec
      ? {
          id: rec.id,
          status: rec.status,
          stage: rec.stage ?? null,
          progress: Number.isFinite(rec.progress) ? rec.progress : 0,
        }
      : { error: "not_found" };
  }

  @Get(":id/detections")
  async detections(@Param("id") id: string) {
    return this.videos.getDetections(id);
  }

  @Get(":id/stream")
  async stream(
    @Param("id") id: string,
    @Req() req: Request,
    @Res() res: Response
  ) {
    const v = await this.videos.getByIdOrThrow(id);
    const filePath = v.path as string;

    // Перевірка існування
    let stat;
    try {
      stat = await fsp.stat(filePath);
    } catch {
      res.status(404).send("video_not_found");
      return;
    }

    const fileSize = stat.size;
    const range = req.headers.range;

    if (range) {
      // bytes=start-end
      const [startStr, endStr] = range.replace(/bytes=/, "").split("-");
      const start = Number.parseInt(startStr, 10) || 0;
      const end = endStr ? Number.parseInt(endStr, 10) : fileSize - 1;
      const chunkSize = Math.max(0, end - start + 1);

      res.status(206);
      res.setHeader("Content-Range", `bytes ${start}-${end}/${fileSize}`);
      res.setHeader("Accept-Ranges", "bytes");
      res.setHeader("Content-Length", String(chunkSize));
      res.setHeader("Content-Type", "video/mp4");

      const stream = fs.createReadStream(filePath, { start, end });
      stream.pipe(res);
    } else {
      res.status(200);
      res.setHeader("Content-Length", String(fileSize));
      res.setHeader("Accept-Ranges", "bytes");
      res.setHeader("Content-Type", "video/mp4");

      fs.createReadStream(filePath).pipe(res);
    }
  }

  @Get()
  async list(@Query("limit") limit = "50") {
    return this.videos.listVideos(Number(limit) || 50);
  }

  @Get(":id")
  async one(@Param("id") id: string) {
    const v = await this.videos.getByIdOrThrow(id);
    return {
      id: v.id,
      filename: v.filename,
      status: v.status,
      stage: v.stage,
      progress: v.progress,
      created_at: v.created_at,
    };
  }
}
