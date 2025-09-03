from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional

app = FastAPI()

class InferVideoRequest(BaseModel):
    video_path: str
    fps_sample: Optional[int] = 5

@app.get("/healthz")
async def healthz():
    return {"ok": True}

@app.post("/infer/video")
async def infer_video(req: InferVideoRequest):
    # Stub for PoC skeleton — will be implemented in next task
    return {"video_path": req.video_path, "detections": []}