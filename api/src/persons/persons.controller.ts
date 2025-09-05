import {
  Controller,
  Get,
  Post,
  Param,
  Query,
  Body,
  Patch,
  UploadedFiles,
  UseInterceptors,
  ParseIntPipe,
} from "@nestjs/common";
import { FilesInterceptor } from "@nestjs/platform-express";
import { MulterOptions } from "@nestjs/platform-express/multer/interfaces/multer-options.interface";
import * as multer from "multer";

import { PersonsService } from "./persons.service.js";
import { CreatePersonDto, UpdatePersonDto } from "./dto.js";

const uploadOpts: MulterOptions = {
  storage: multer.memoryStorage(),
  limits: { fileSize: 10 * 1024 * 1024, files: 12 }, // до 12 фото по 10MB
};

@Controller("persons")
export class PersonsController {
  constructor(private readonly svc: PersonsService) {}

  @Post()
  async create(@Body() dto: CreatePersonDto) {
    return this.svc.createPerson(dto.display_name);
  }

  @Get()
  async list(
    @Query("limit", new ParseIntPipe({ optional: true })) limit = 20,
    @Query("offset", new ParseIntPipe({ optional: true })) offset = 0
  ) {
    return this.svc.listPersons(limit, offset);
  }

  @Get(":id")
  async get(@Param("id") id: string) {
    return this.svc.getPerson(id);
  }

  @Patch(":id")
  async update(@Param("id") id: string, @Body() dto: UpdatePersonDto) {
    return this.svc.updatePerson(id, dto.display_name);
  }

  @Post(":id/photos")
  @UseInterceptors(FilesInterceptor("files", 12, uploadOpts))
  async addPhotos(
    @Param("id") id: string,
    @UploadedFiles() files: Express.Multer.File[]
  ) {
    return this.svc.addPhotos(id, files);
  }
}
