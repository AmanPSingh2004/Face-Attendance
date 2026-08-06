from fastapi import FastAPI, UploadFile,File
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel
import uvicorn
import sys
import subprocess
import cv2
import os
import numpy as np

from pathlib import Path
import time


MODEL_NAME = os.getenv("MODEL_NAME", "arcface")
#MODEL_NAME = "facenet"

CAPTURE_DIR = Path("captures")
CAPTURE_DIR.mkdir(exist_ok=True)


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "null",
  "http://localhost:3000",
  "http://127.0.0.1:3000",
  "http://192.168.1.23:8000",  # your LAN URL
  "https://192.168.1.23:8443", # if you use https later
  "null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount('/static', StaticFiles(directory='static'), name ='static')

@app.get("/")
def home():
    return FileResponse("static/index.html")


# program.py

t0 =0


@app.post("/api/capture/{year}")
async def capture(year: str, file: UploadFile = File(...)):
    t0 = time.time()
    img_bytes = await file.read()
   # print("read bytes:", len(img_bytes), "in", time.time()-t0)

    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    #print("decoded:", None if frame_bgr is None else frame_bgr.shape, "in", time.time()-t0)

    if frame_bgr is None:
        return {"ok": False, "error": "Invalid image"}

    fname = CAPTURE_DIR / f"{year}.jpg"
    cv2.imwrite(str(fname), frame_bgr)
    #print("saved:", fname, "in", time.time()-t0)

    print("starting model...")
    run_program(str(fname))

    t2 = time.time()
    present = []
    print("model finished in", t2 - t0)
    for stud in os.listdir("CSFrame_2_retina"):
        present.append(stud)


    return { "students present": present}

def run_program(image_path: str):
    if MODEL_NAME == "facenet":
        script = "facenet_.py"
    elif MODEL_NAME == "arcface":
        script = "retinaFace.py"

    else:
        return {"error": "Unknown model"}

    r = subprocess.run(
        [sys.executable, script, "--image", image_path],
        text=True,
        timeout= 800
    )



    return {
        #"model_used": MODEL_NAME,
        "returncode": r.returncode,
      #  "stdout": r.stdout[-1000:],
      #  "stderr": r.stderr[-1000:]
    }






if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)