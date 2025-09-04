import { Module } from "@nestjs/common";
import { VideosController } from "./videos.controller.js";
import { VideosService } from "./videos.service.js";
import { DatabaseService } from "../db/database.service.js";
import { InferService } from "../infer/infer.service.js";

@Module({
  controllers: [VideosController],
  providers: [VideosService, DatabaseService, InferService],
  exports: [VideosService],
})
export class VideosModule {}
