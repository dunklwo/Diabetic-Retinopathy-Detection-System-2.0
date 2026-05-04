from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn as nn
import timm
import numpy as np
import cv2
from PIL import Image
import io

app = Flask(__name__)
CORS(app)

# ── Model definition (exact match to training) ──────────────────
# head.0 = Linear(384, 128)   ← from checkpoint
# head.1 = GELU
# head.2 = Dropout
# head.3 = Linear(128, 1)     ← from checkpoint
class GreenRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model(
            'vit_small_patch14_reg4_dinov2',
            img_size=384,
            num_classes=0
        )
        self.head = nn.Sequential(
            nn.Linear(self.vit.num_features, 128),  # head.0
            nn.GELU(),                               # head.1
            nn.Dropout(0.3),                         # head.2
            nn.Linear(128, 1)                        # head.3
        )

    def forward(self, x):
        return self.head(self.vit(x)).squeeze(1)

# ── Load model ───────────────────────────────────────────────────
print("Loading ViT model...")
model = GreenRegressor()

state_dict = torch.load(
    'vit_green_best.pth',
    map_location='cpu',
    weights_only=False
)
model.load_state_dict(state_dict, strict=True)
model.eval()

print("=" * 50)
print("  Model loaded successfully!")
print("  RETFound-Green ViT | Kappa: 0.9087")
print("=" * 50)

# Thresholds from training
THRESHOLDS = [0.5, 1.5, 2.5, 3.5]

# ── Preprocessing (matches training exactly) ─────────────────────
def crop_image(img, tol=7):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if mask.any():
        return img[np.ix_(mask.any(1), mask.any(0))]
    return img

def circle_crop(img):
    img = crop_image(img)
    h, w, _ = img.shape
    side = max(h, w)
    img = cv2.resize(img, (side, side))
    x, y = side // 2, side // 2
    r = min(x, y)
    mask = np.zeros((side, side), np.uint8)
    cv2.circle(mask, (x, y), r, 1, -1)
    return crop_image(cv2.bitwise_and(img, img, mask=mask))

def preprocess(img_array):
    img = circle_crop(img_array)
    img = cv2.resize(img, (384, 384))
    img = cv2.addWeighted(img, 4, cv2.GaussianBlur(img, (0, 0), 10), -4, 128)
    img = img.astype(np.float32) / 255.0
    img = (img - 0.5) / 0.5
    tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
    return tensor

def raw_to_grade(raw):
    raw = float(np.clip(raw, 0, 4))
    for i, t in enumerate(THRESHOLDS):
        if raw < t:
            return i
    return 4

def grade_to_probs(raw):
    raw = float(np.clip(raw, 0, 4))
    lo = int(raw)
    hi = min(lo + 1, 4)
    frac = raw - lo
    probs = [0.0] * 5
    probs[lo] = round(1 - frac, 4)
    if hi != lo:
        probs[hi] = round(frac, 4)
    return probs

# ── Routes ───────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400

        file_bytes = request.files['file'].read()
        img_pil = Image.open(io.BytesIO(file_bytes)).convert('RGB')
        img_np  = np.array(img_pil)

        tensor = preprocess(img_np)

        with torch.no_grad():
            raw = model(tensor).item()

        grade = raw_to_grade(raw)
        probs = grade_to_probs(raw)

        print(f"  Prediction: raw={raw:.4f}, grade={grade}")

        return jsonify({
            'grade': grade,
            'probabilities': probs,
            'raw': round(raw, 4)
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok',
        'model': 'RETFound-Green ViT',
        'kappa': 0.9087
    })

@app.route('/', methods=['GET'])
def home():
    return jsonify({'message': 'RetinaScan API running. POST /predict to classify.'})

# ── Start ────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nRetinaScan server running at http://localhost:5000")
    print("Open index.html in your browser to use the app.\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
