import { Controller, Get, Param, Post, UploadedFile, UseInterceptors } from '@nestjs/common';
import { FileInterceptor } from '@nestjs/platform-express';
import multer, { diskStorage } from 'multer';
import { v4 as uuidv4 } from 'uuid';
import path from 'node:path';
import { VideosService } from './videos.service.js';

const storageDir = process.env.API_STORAGE_DIR || '/data/videos';

@Controller('videos')
export class VideosController {
  constructor(private readonly videos: VideosService) {}

  @Post()
  @UseInterceptors(FileInterceptor('file', {
    storage: diskStorage({
      destination: (_req, _file, cb) => cb(null, storageDir),
      filename: (_req, file, cb) => {
        const id = uuidv4();
        const ext = path.extname(file.originalname || '.mp4') || '.mp4';
        cb(null, `${id}${ext}`);
      },
    }),
    limits: { fileSize: 1024 * 1024 * 1024 }, // 1GB
  }))
  async upload(@UploadedFile() file: Express.Multer.File) {
    const rec = await this.videos.createVideoRecord(file.filename, path.join(storageDir, file.filename));
    return { id: rec.id, status: rec.status };
  }

  @Get(':id/status')
  async status(@Param('id') id: string) {
    const rec = await this.videos.getStatus(id);
    return rec ? { id: rec.id, status: rec.status } : { error: 'not_found' };
  }
}