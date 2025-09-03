import { Module } from '@nestjs/common';
import { HealthController } from './health.controller.js';
import { DatabaseService } from './db/database.service.js';
import { VideosModule } from './videos/videos.module.js';

@Module({
  imports: [VideosModule],
  controllers: [HealthController],
  providers: [DatabaseService],
})
export class AppModule {}