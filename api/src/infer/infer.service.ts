import { Injectable, Logger } from "@nestjs/common";
import fs from "node:fs/promises";

@Injectable()
export class InferService {
  private base = process.env.PY_INFER_URL || "http://infer:8000";
  private readonly log = new Logger(InferService.name);

  private truncate(s: string, max = 500) {
    if (!s) return s;
    return s.length > max ? `${s.slice(0, max)}…(${s.length}B)` : s;
  }

  async inferVideo(videoPath: string, fpsSample = 5): Promise<any> {
    const t0 = Date.now();
    this.log.log(
      `inferVideo:start path=${videoPath} fps=${fpsSample} base=${this.base}`
    );

    try {
      // primary: by path
      const res = await fetch(`${this.base}/infer/video`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({
          video_path: videoPath,
          fps_sample: fpsSample,
          return_embeddings: true,
          return_emotions: true,
          return_actions: true,
        }),
      });

      if (!res.ok) {
        const body = await res.text().catch(() => "");
        this.log.warn(
          `infer:/infer/video status=${res.status} body=${this.truncate(body)}`
        );

        // fallback: upload file
        const data = await fs.readFile(videoPath);
        this.log.log(`infer:/infer/upload start size=${data.length}B`);
        const up = await fetch(`${this.base}/infer/upload`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({
            data_b64: data.toString("base64"),
            fps_sample: fpsSample,
          }),
        });
        if (!up.ok) {
          const ub = await up.text().catch(() => "");
          this.log.error(
            `infer:/infer/upload status=${up.status} body=${this.truncate(ub)}`
          );
          throw new Error(`infer_upload_failed:${up.status}`);
        }
        const json = await up.json();
        const det = Array.isArray(json?.detections)
          ? json.detections.length
          : 0;
        this.log.log(
          `infer:done via upload det=${det} dur_ms=${Date.now() - t0}`
        );
        return json;
      }

      const json = await res.json();
      const det = Array.isArray(json?.detections) ? json.detections.length : 0;
      this.log.log(`infer:done via path det=${det} dur_ms=${Date.now() - t0}`);
      return json;
    } catch (e: any) {
      this.log.error(
        `inferVideo:fail after ${Date.now() - t0}ms: ${e?.message}`,
        e?.stack
      );
      throw e;
    }
  }
}
