import { Module } from "@nestjs/common";
import { PersonsController } from "./persons.controller.js";
import { DatabaseService } from "../db/database.service.js";

@Module({ controllers: [PersonsController], providers: [DatabaseService] })
export class PersonsModule {}
