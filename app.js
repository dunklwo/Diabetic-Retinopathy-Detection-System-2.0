/**
 * RetinaScan AI — Diabetic Retinopathy Classifier
 * app.js
 *
 * ─────────────────────────────────────────────────────────────────────────
 * HOW TO CONNECT YOUR MODEL
 * ─────────────────────────────────────────────────────────────────────────
 * Option A: Flask/FastAPI backend (recommended for .h5 model)
 *   1. Create a Python server that loads your best_dr_model.h5 / dr_model.h5
 *   2. Expose a POST endpoint, e.g. POST /predict
 *      - Accepts: multipart/form-data with field "file" (the image)
 *      - Returns: { "grade": 2, "probabilities": [0.05, 0.08, 0.72, 0.10, 0.05] }
 *   3. Set API_ENDPOINT below to your server URL
 *
 * Option B: TensorFlow.js (run model in-browser, no server needed)
 *   1. Convert: tensorflowjs_converter --input_format=keras best_dr_model.h5 tfjs_model/
 *   2. Host the tfjs_model/ folder alongside these files
 *   3. Set USE_TFJS = true and update TFJS_MODEL_PATH
 *
 * Option C: Hugging Face / Replicate / Modal API
 *   Just set API_ENDPOINT to your hosted inference URL.
 * ─────────────────────────────────────────────────────────────────────────
 */

// ── Configuration ───────────────────────────────────────────────────────
const CONFIG = {
  API_ENDPOINT: "http://localhost:5000/predict",   // ← your backend URL
  USE_TFJS: false,                                  // ← set true to use TF.js
  TFJS_MODEL_PATH: "./tfjs_model/model.json",       // ← TF.js model path
  IMAGE_SIZE: 320,                                  // model input size
  DEMO_MODE: false,                                  // set false when backend ready
};

// ── DR Grade Metadata ────────────────────────────────────────────────────
const GRADES = [
  {
    label: "No DR",
    desc: "No diabetic retinopathy detected",
    color: "#4dffb0",
    rec: "No retinopathy signs detected. Continue routine annual screening and maintain good glycemic control.",
  },
  {
    label: "Mild NPDR",
    desc: "Mild Non-Proliferative Diabetic Retinopathy",
    color: "#b8ff6e",
    rec: "Mild retinopathy with microaneurysms. Schedule a follow-up with your ophthalmologist within 12 months. Optimize blood glucose and blood pressure management.",
  },
  {
    label: "Moderate NPDR",
    desc: "Moderate Non-Proliferative Diabetic Retinopathy",
    color: "#ffdd57",
    rec: "Moderate retinopathy detected. Refer to an ophthalmologist within 6 months. Intensify glycemic control. Regular monitoring is essential.",
  },
  {
    label: "Severe NPDR",
    desc: "Severe Non-Proliferative Diabetic Retinopathy",
    color: "#ff9640",
    rec: "Severe retinopathy requiring urgent ophthalmology referral within 1 month. High risk of progression to proliferative DR. Laser treatment may be considered.",
  },
  {
    label: "Proliferative DR",
    desc: "Proliferative Diabetic Retinopathy",
    color: "#ff4f4f",
    rec: "⚠️ Proliferative DR detected — urgent referral required immediately. Neovascularization is present. Laser photocoagulation or anti-VEGF treatment may be needed to prevent vision loss.",
  },
];

// ── State ────────────────────────────────────────────────────────────────
let selectedFile = null;
let tfModel = null;

// ── DOM References ───────────────────────────────────────────────────────
const dropZone    = document.getElementById("dropZone");
const fileInput   = document.getElementById("fileInput");
const previewArea = document.getElementById("previewArea");
const previewImg  = document.getElementById("previewImg");
const imageMeta   = document.getElementById("imageMeta");
const resetBtn    = document.getElementById("resetBtn");
const analyzeBtn  = document.getElementById("analyzeBtn");
const resultsPanel  = document.getElementById("resultsPanel");
const loadingPanel  = document.getElementById("loadingPanel");
const confBars      = document.getElementById("confBars");
const severityLabel = document.getElementById("severityLabel");
const severityDesc  = document.getElementById("severityDesc");
const gradeValue    = document.getElementById("gradeValue");
const recommendationBox = document.getElementById("recommendationBox");
const recText       = document.getElementById("recText");

// ── Drag & Drop ──────────────────────────────────────────────────────────
dropZone.addEventListener("click", () => fileInput.click());

dropZone.addEventListener("dragover", e => {
  e.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", e => {
  e.preventDefault();
  dropZone.classList.remove("drag-over");
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) handleFile(file);
});

fileInput.addEventListener("change", e => {
  const file = e.target.files[0];
  if (file) handleFile(file);
});

// ── File Handling ────────────────────────────────────────────────────────
function handleFile(file) {
  selectedFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  imageMeta.textContent = `${file.name} · ${(file.size / 1024).toFixed(1)} KB · ${file.type.split("/")[1].toUpperCase()}`;

  // Show preview, hide drop zone
  dropZone.style.display = "none";
  previewArea.style.display = "block";

  // Enable analyze button
  analyzeBtn.disabled = false;
  analyzeBtn.querySelector(".btn-text").textContent = "Analyze Fundus Image";

  // Reset results
  resultsPanel.style.display = "none";
  loadingPanel.style.display = "none";
}

resetBtn.addEventListener("click", () => {
  selectedFile = null;
  fileInput.value = "";
  previewImg.src = "";
  previewArea.style.display = "none";
  dropZone.style.display = "block";
  analyzeBtn.disabled = true;
  analyzeBtn.querySelector(".btn-text").textContent = "Select Image to Analyze";
  resultsPanel.style.display = "none";
  loadingPanel.style.display = "none";
});

// ── Analyze ──────────────────────────────────────────────────────────────
analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  showLoading();

  try {
    let result;

    if (CONFIG.DEMO_MODE) {
      // Demo mode: simulate API response with mock data
      result = await simulatePrediction(selectedFile);
    } else if (CONFIG.USE_TFJS) {
      result = await predictTFJS(selectedFile);
    } else {
      result = await predictBackend(selectedFile);
    }

    showResults(result);
  } catch (err) {
    console.error("Prediction failed:", err);
    hideLoading();
    alert(`Analysis failed: ${err.message}\n\nCheck the API_ENDPOINT in app.js or enable DEMO_MODE.`);
  }
});

// ── Loading UI ───────────────────────────────────────────────────────────
function showLoading() {
  resultsPanel.style.display = "none";
  loadingPanel.style.display = "flex";
  analyzeBtn.disabled = true;

  // Step animation
  const steps = ["step1", "step2", "step3"];
  steps.forEach(id => {
    document.getElementById(id).classList.remove("active", "done");
  });
  document.getElementById("step1").classList.add("active");

  let i = 0;
  const stepInterval = setInterval(() => {
    if (i >= steps.length) { clearInterval(stepInterval); return; }
    if (i > 0) {
      document.getElementById(steps[i - 1]).classList.remove("active");
      document.getElementById(steps[i - 1]).classList.add("done");
    }
    document.getElementById(steps[i]).classList.add("active");
    i++;
  }, 800);
}

function hideLoading() {
  loadingPanel.style.display = "none";
  analyzeBtn.disabled = false;
}

// ── Results UI ───────────────────────────────────────────────────────────
function showResults({ grade, probabilities }) {
  setTimeout(() => {
    hideLoading();

    const g = GRADES[grade];
    const classifierPanel = document.querySelector(".classifier-panel");

    // Remove old grade themes
    classifierPanel.className = classifierPanel.className.replace(/grade-theme-\d/g, "").trim();
    classifierPanel.classList.add(`grade-theme-${grade}`);

    // Severity
    severityLabel.textContent = g.label;
    severityDesc.textContent  = g.desc;
    gradeValue.textContent    = grade;
    recText.textContent       = g.rec;

    // Confidence bars
    confBars.innerHTML = "";
    probabilities.forEach((prob, idx) => {
      const pct = (prob * 100).toFixed(1);
      const isActive = idx === grade;
      const row = document.createElement("div");
      row.className = `conf-row${isActive ? " active" : ""}`;
      row.innerHTML = `
        <div class="conf-label">${GRADES[idx].label}</div>
        <div class="conf-bar-track">
          <div class="conf-bar-fill" style="width:0%; background:${GRADES[idx].color}"></div>
        </div>
        <div class="conf-pct">${pct}%</div>
      `;
      confBars.appendChild(row);

      // Animate bar
      requestAnimationFrame(() => {
        setTimeout(() => {
          row.querySelector(".conf-bar-fill").style.width = `${pct}%`;
        }, 50 + idx * 80);
      });
    });

    resultsPanel.style.display = "flex";
    analyzeBtn.disabled = false;
    analyzeBtn.querySelector(".btn-text").textContent = "Re-Analyze";
    resultsPanel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, 2600);
}

// ── Backend Prediction (Flask/FastAPI) ───────────────────────────────────
async function predictBackend(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(CONFIG.API_ENDPOINT, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(`Server error ${response.status}: ${text}`);
  }

  const data = await response.json();
  // Expected response shape: { "grade": 2, "probabilities": [0.05, 0.08, 0.72, 0.10, 0.05] }
  return {
    grade: data.grade,
    probabilities: data.probabilities,
  };
}

// ── TensorFlow.js In-Browser Prediction ─────────────────────────────────
async function predictTFJS(file) {
  if (!window.tf) throw new Error("TensorFlow.js not loaded. Add <script src='https://cdn.jsdelivr.net/npm/@tensorflow/tfjs'> to index.html.");

  if (!tfModel) {
    tfModel = await tf.loadLayersModel(CONFIG.TFJS_MODEL_PATH);
    console.log("TF.js model loaded.");
  }

  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      try {
        const tensor = tf.browser.fromPixels(img)
          .resizeBilinear([CONFIG.IMAGE_SIZE, CONFIG.IMAGE_SIZE])
          .expandDims(0)
          .cast("float32")
          .div(255.0);

        const prediction = tfModel.predict(tensor);
        const values = prediction.dataSync();

        // Model output is regression (0-4), convert to probabilities
        const rawGrade = Math.round(Math.min(Math.max(values[0], 0), 4));
        const probs = gradeToProbs(values[0]);

        resolve({ grade: rawGrade, probabilities: probs });
        tensor.dispose();
        prediction.dispose();
      } catch (err) { reject(err); }
    };
    img.onerror = () => reject(new Error("Failed to load image for TF.js"));
    img.src = URL.createObjectURL(file);
  });
}

// Convert a regression output (0-4) into soft probabilities for display
function gradeToProbs(rawValue) {
  const probs = [0, 0, 0, 0, 0];
  const clipped = Math.min(Math.max(rawValue, 0), 4);
  const lower = Math.floor(clipped);
  const upper = Math.min(lower + 1, 4);
  const frac = clipped - lower;
  probs[lower] = +(1 - frac).toFixed(3);
  if (upper !== lower) probs[upper] = +frac.toFixed(3);
  return probs;
}

// ── Demo / Simulation Mode ───────────────────────────────────────────────
async function simulatePrediction(file) {
  await new Promise(r => setTimeout(r, 2400)); // Simulate latency

  // Generate a plausible random result (replace with real model output)
  const grade = Math.floor(Math.random() * 5); // 0-4
  const probs = generateDemoProbs(grade);
  return { grade, probabilities: probs };
}

function generateDemoProbs(grade) {
  // Main class gets high confidence, others get small noise
  const raw = [0, 0, 0, 0, 0].map((_, i) => {
    if (i === grade) return 0.55 + Math.random() * 0.35;
    return Math.random() * 0.12;
  });
  const sum = raw.reduce((a, b) => a + b, 0);
  return raw.map(v => +((v / sum).toFixed(4)));
}

// ── Python Backend Starter Code (printed to console) ─────────────────────
console.log(`
╔══════════════════════════════════════════════════════════════════╗
║  RetinaScan AI — Backend Setup Guide                            ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  1. Install dependencies:                                        ║
║     pip install flask flask-cors tensorflow pillow numpy        ║
║                                                                  ║
║  2. Create app_backend.py:                                       ║
║                                                                  ║
║  from flask import Flask, request, jsonify                       ║
║  from flask_cors import CORS                                     ║
║  import tensorflow as tf, numpy as np                           ║
║  from PIL import Image                                           ║
║  import io                                                       ║
║                                                                  ║
║  app = Flask(__name__)                                           ║
║  CORS(app)                                                       ║
║  model = tf.keras.models.load_model('best_dr_model.h5',         ║
║                                      compile=False)              ║
║                                                                  ║
║  @app.route('/predict', methods=['POST'])                        ║
║  def predict():                                                  ║
║      file = request.files['file'].read()                         ║
║      img = Image.open(io.BytesIO(file)).convert('RGB')           ║
║      img = img.resize((320, 320))                                ║
║      arr = np.array(img) / 255.0                                 ║
║      arr = np.expand_dims(arr, 0).astype('float32')              ║
║      pred = model.predict(arr)[0][0]                             ║
║      grade = int(np.clip(round(pred), 0, 4))                     ║
║      probs = grade_to_probs(pred)                                ║
║      return jsonify({'grade': grade, 'probabilities': probs})    ║
║                                                                  ║
║  def grade_to_probs(v):                                          ║
║      v = max(0, min(4, v))                                       ║
║      lo, hi = int(v), min(int(v)+1, 4)                          ║
║      f = v - lo                                                  ║
║      p = [0.0]*5                                                 ║
║      p[lo] = round(1-f, 4)                                       ║
║      if hi != lo: p[hi] = round(f, 4)                           ║
║      return p                                                    ║
║                                                                  ║
║  if __name__ == '__main__': app.run(port=5000)                   ║
║                                                                  ║
║  3. Run: python app_backend.py                                   ║
║  4. Set CONFIG.DEMO_MODE = false in app.js                       ║
║                                                                  ║
╚══════════════════════════════════════════════════════════════════╝
`);

console.log("🔵 RetinaScan AI loaded. DEMO_MODE:", CONFIG.DEMO_MODE);
console.log("📡 API Endpoint:", CONFIG.API_ENDPOINT);
