import gradio as gr
import torch
import torch.nn as nn
import timm
import numpy as np
import cv2
from PIL import Image

# ── Model ────────────────────────────────────────────────────────
class GreenRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = timm.create_model(
            'vit_small_patch14_reg4_dinov2',
            img_size=384,
            num_classes=0
        )
        self.head = nn.Sequential(
            nn.Linear(self.vit.num_features, 128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.head(self.vit(x)).squeeze(1)

print("Loading model...")
model = GreenRegressor()
state_dict = torch.load('vit_green_best.pth', map_location='cpu', weights_only=False)
model.load_state_dict(state_dict, strict=True)
model.eval()
print("Model loaded!")

THRESHOLDS = [0.5, 1.5, 2.5, 3.5]
GRADES = [
    ("No DR", "No diabetic retinopathy detected. Routine annual screening recommended."),
    ("Mild NPDR", "Mild retinopathy. Annual follow-up with ophthalmologist recommended."),
    ("Moderate NPDR", "Moderate retinopathy. Review within 6 months. Optimize glucose control."),
    ("Severe NPDR", "Severe retinopathy. Urgent ophthalmology referral within 1 month."),
    ("Proliferative DR", "⚠️ Proliferative DR. Immediate treatment required to prevent vision loss."),
]

# ── Preprocessing ─────────────────────────────────────────────────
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
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)

# ── Predict function ──────────────────────────────────────────────
def predict(image):
    if image is None:
        return "Please upload an image.", "", {}

    img_np = np.array(image.convert('RGB'))
    tensor = preprocess(img_np)

    with torch.no_grad():
        raw = model(tensor).item()

    raw = float(np.clip(raw, 0, 4))
    grade = 4
    for i, t in enumerate(THRESHOLDS):
        if raw < t:
            grade = i
            break

    label, recommendation = GRADES[grade]

    # Probabilities for display
    lo = int(raw)
    hi = min(lo + 1, 4)
    frac = raw - lo
    probs = {GRADES[i][0]: 0.0 for i in range(5)}
    probs[GRADES[lo][0]] = round(1 - frac, 4)
    if hi != lo:
        probs[GRADES[hi][0]] = round(frac, 4)

    result = f"**Grade {grade} — {label}**\n\n{recommendation}\n\n*Raw score: {raw:.3f} | Quadratic Kappa: 0.9087*"
    disclaimer = "⚠️ For research purposes only. Not a substitute for professional medical diagnosis."

    return result, disclaimer, probs

# ── Gradio UI ─────────────────────────────────────────────────────
with gr.Blocks(title="RetinaScan AI", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 👁️ RetinaScan AI — Diabetic Retinopathy Classifier")
    gr.Markdown("Upload a retinal fundus image to classify DR severity (Grade 0–4) using RETFound-Green ViT.")

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="pil", label="Upload Fundus Image")
            submit_btn  = gr.Button("Analyze Image", variant="primary")
        with gr.Column():
            result_out      = gr.Markdown(label="Result")
            disclaimer_out  = gr.Markdown()
            probs_out       = gr.Label(label="Class Probabilities", num_top_classes=5)

    submit_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[result_out, disclaimer_out, probs_out]
    )

    gr.Markdown("---")
    gr.Markdown("**Model:** RETFound-Green ViT | **Dataset:** APTOS 2019 | **Best Kappa:** 0.9087")

demo.launch()