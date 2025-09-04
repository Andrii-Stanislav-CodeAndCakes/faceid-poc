import { Module } from "@nestjs/common";
import { ReviewController } from "./review.controller.js";
import { DatabaseService } from "../db/database.service.js";

@Module({ controllers: [ReviewController], providers: [DatabaseService] })
export class ReviewModule {}
