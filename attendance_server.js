const express = require("express");
const multer = require("multer");
const path = require("path");
const { spawn } = require("child_process");

const app = express();

const fs = require("fs");

// Serve public folder
app.use(express.static(path.join(__dirname, "public")));

// Multer storage
const storage = multer.diskStorage({
  destination: (req, file, cb) => cb(null, "uploads/"),
  filename: (req, file, cb) => {
    const ext = path.extname(file.originalname);
    const baseName = path
      .basename(file.originalname, ext)
      .replace(/[^a-zA-Z0-9_-]/g, "_");

    cb(null, baseName + "_" + Date.now() + ext);
  }
});

const upload = multer({ storage });

app.post("/upload", upload.single("image"), (req, res) => {
  console.log("Uploaded file:", req.file);
  console.log("Body:", req.body); //  debug: should show { batch: "23" }

  const batch = String(req.body.batch || "").trim();
  if (!batch) {
    return res.status(400).json({ ok: false, error: "batch is required" });
  }

  const pythonProcess = spawn("python", [
    "retinaFace.py",
    "--image", req.file.path,
    "--batch", batch
  ]);

  let result = "";
  let errorOutput = "";

  pythonProcess.stdout.on("data", (data) => {
    result += data.toString();
  });

  pythonProcess.stderr.on("data", (data) => {
    errorOutput += data.toString();
  });

  pythonProcess.on("close", (code) => {
    console.log("python exit code:", code);
    console.log("stderr:", errorOutput);
    console.log("stdout:", result);

    if (code !== 0) {
      return res.status(500).json({ ok: false, error: errorOutput });
    }

    const fs = require("fs");

const present = fs.readFileSync("present_retina_names.txt", "utf8")
  .split("\n")
  .map(x => x.trim())
  .filter(Boolean);


console.log(present);

    res.json({
      ok: true,
      originalName: req.file.originalname,
      savedAs: req.file.filename,
      batch,
      pythonOutput: result.trim(),
      students_present: present
    });
  });
});

app.listen(3000, () => console.log("http://localhost:3000"));