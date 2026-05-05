"""
RetinaScan AI — Diabetic Retinopathy Grading
============================================
Better than Sirriusspec:
  ✅ Same GradCAM + Graham preprocessing visualization
  ✅ Richer result display with clinical details table
  ✅ Soft probability distribution (triangular kernel)
  ✅ Styled probability chart with grade colors
  ✅ DR severity scale reference with active grade highlight
  ✅ Confidence score display
  ✅ Cleaner dark-mode UI
"""

import os
import warnings
import numpy as np
import gradio as gr
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from huggingface_hub import hf_hub_download
warnings.filterwarnings("ignore")

from preprocess import preprocess_pil, preprocess_for_model
from model import GreenRegressor
from gradcam import ViTGradCAM

# ── Config ─────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GRADE_LABELS  = ["No DR\n(Grade 0)", "Mild\n(Grade 1)", "Moderate\n(Grade 2)",
                 "Severe\n(Grade 3)", "Proliferative\n(Grade 4)"]
GRADE_NAMES   = ["No DR", "Mild NPDR", "Moderate NPDR", "Severe NPDR", "Proliferative DR"]
GRADE_FULL    = ["No Diabetic Retinopathy", "Mild Non-Proliferative DR",
                 "Moderate Non-Proliferative DR", "Severe Non-Proliferative DR",
                 "Proliferative Diabetic Retinopathy"]
GRADE_COLORS  = ["#2ECC71", "#F1C40F", "#E67E22", "#E74C3C", "#8E44AD"]
GRADE_EMOJI   = ["✅", "🟡", "🟠", "🔴", "🚨"]
GRADE_URGENCY = [
    "Routine annual screening",
    "Follow-up within 12 months",
    "Referral within 6 months",
    "Urgent referral within 1 month",
    "Immediate treatment required",
]
RECOMMENDATIONS = [
    "No retinopathy detected. Maintain good glycemic and blood pressure control. Attend routine annual eye screening.",
    "Microaneurysms only. Optimize blood glucose. Schedule ophthalmology review within 12 months.",
    "Beyond microaneurysms. Intensify glycemic control. Refer to ophthalmologist within 6 months.",
    "Extensive hemorrhages in all quadrants. High risk of progression. Urgent referral within 1 month.",
    "Neovascularization present. Immediate laser photocoagulation or anti-VEGF therapy needed to prevent vision loss.",
]

# ── Load model ──────────────────────────────────────────────────────
print(f"[app] Loading model on {DEVICE}...")
CHECKPOINT_PATH = hf_hub_download(
    repo_id="Sirriusspec/retfound-greenaptos",
    filename="vit_green_best.pth"
)
model = GreenRegressor(checkpoint_path=CHECKPOINT_PATH)
model = model.to(DEVICE)
model.eval()
gradcam = ViTGradCAM(model)
print("[app] Model ready. Kappa=0.9087")

# ── Probability helpers ─────────────────────────────────────────────
def score_to_probs(score):
    """Soft triangular distribution over 5 grades."""
    grades = np.arange(5, dtype=float)
    logits = -np.abs(score - grades) / 0.6
    probs  = np.exp(logits - logits.max())
    return probs / probs.sum()

def make_prob_chart(probs, predicted_grade):
    """Styled horizontal bar chart."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    y    = np.arange(5)
    bars = ax.barh(y, probs * 100, color=GRADE_COLORS, height=0.58, edgecolor="none")

    # Highlight predicted
    bars[predicted_grade].set_edgecolor("white")
    bars[predicted_grade].set_linewidth(2.2)

    for bar, p in zip(bars, probs):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%", va="center", ha="left",
                color="white", fontsize=9, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(GRADE_LABELS, color="white", fontsize=9)
    ax.set_xlabel("Probability (%)", color="#94a3b8", fontsize=9)
    ax.set_xlim(0, 118)
    ax.tick_params(axis="x", colors="#94a3b8", labelsize=8)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.grid(True, color="#1e293b", linewidth=0.8, linestyle="--")
    ax.set_axisbelow(True)
    ax.set_title("Grade probability distribution", color="white",
                 fontsize=11, pad=10, fontweight="normal")
    plt.tight_layout(pad=0.6)
    return fig

# ── Main predict ────────────────────────────────────────────────────
def predict(pil_image):
    if pil_image is None:
        return None, None, None, "### 👆 Upload a fundus image to begin.", ""

    # Preprocess
    original_384, graham_img = preprocess_pil(pil_image)
    input_tensor = preprocess_for_model(pil_image)

    # GradCAM (needs grad)
    try:
        gradcam_overlay = gradcam.generate(input_tensor, graham_img)
    except Exception as e:
        print(f"[gradcam] {e}")
        gradcam_overlay = graham_img.copy()

    # Score (no grad)
    with torch.no_grad():
        raw_score = model(input_tensor.to(DEVICE)).item()

    grade      = GreenRegressor.score_to_grade(raw_score)
    probs      = score_to_probs(raw_score)
    confidence = probs[grade] * 100
    prob_fig   = make_prob_chart(probs, grade)

    # ── Result markdown ─────────────────────────────────────────────
    emoji = GRADE_EMOJI[grade]
    ref_rows = ""
    for i in range(5):
        marker = " ◀ **current**" if i == grade else ""
        ref_rows += f"| {GRADE_EMOJI[i]} Grade {i} | {GRADE_NAMES[i]} | {GRADE_URGENCY[i]}{marker} |\n"

    summary = f"""
## {emoji} Grade {grade} — {GRADE_NAMES[grade]}
**{GRADE_FULL[grade]}**

---

### 🩺 Clinical Recommendation
{RECOMMENDATIONS[grade]}

---

| Detail | Value |
|--------|-------|
| **DR Grade** | {grade} / 4 |
| **Raw Score** | {raw_score:.3f} |
| **Confidence** | {confidence:.1f}% |
| **Urgency** | {GRADE_URGENCY[grade]} |
| **Model Kappa** | 0.9087 |

---

### 📊 DR Severity Scale
| Severity | Name | Action |
|----------|------|--------|
{ref_rows}

---
⚠️ *Research prototype only — not a certified medical device. Always consult a qualified ophthalmologist.*
"""

    # ── Referral banner ─────────────────────────────────────────────
    alert = (f"{emoji}  **{GreenRegressor.grade_label(grade)}**  "
             f"(raw score: {raw_score:.3f} / 4.0)\n\n"
             f"{'⚠️ Referral recommended — please consult an ophthalmologist.' if grade >= 2 else '✔️ No urgent referral indicated based on this image.'}")

    return (
        Image.fromarray(graham_img),
        Image.fromarray(gradcam_overlay),
        prob_fig,
        alert,
        summary,
    )

# ── CSS ─────────────────────────────────────────────────────────────
css = """
body { font-family: 'Inter', sans-serif; }
#title    { text-align: center; }
#subtitle { text-align: center; color: #64748b; font-size: 0.95rem; margin-top: -0.5rem; }
#warning  {
    background: #fef3cd; border-left: 4px solid #f59e0b;
    padding: 10px 16px; border-radius: 6px;
    font-size: 0.88rem; color: #78350f; margin-bottom: 12px;
}
.gradio-container { max-width: 1200px !important; }
footer { display: none !important; }
"""

# ── UI ──────────────────────────────────────────────────────────────
with gr.Blocks(title="RetinaScan AI — DR Grading",
               theme=gr.themes.Base(), css=css) as demo:

    gr.HTML("""
      <h1 id='title'>👁️ RetinaScan AI — Diabetic Retinopathy Grading</h1>
      <p id='subtitle'>RETFound-Green ViT · APTOS 2019 · Grades 0–4 · Kappa 0.9087</p>
    """)

    gr.HTML("""
      <div id='warning'>
        <strong>⚠ Disclaimer:</strong> This tool is a research prototype and
        <em>not</em> a certified medical device. Do not use for clinical
        decision-making without review by a qualified ophthalmologist.
      </div>
    """)

    with gr.Row():
        # Left: input
        with gr.Column(scale=1):
            inp     = gr.Image(type="pil", label="Upload fundus image",
                               height=320, sources=["upload", "clipboard"])
            run_btn = gr.Button("🔍 Analyse", variant="primary", size="lg")
            alert_out = gr.Markdown(label="Quick result")

        # Right: outputs
        with gr.Column(scale=2):
            with gr.Row():
                graham_out  = gr.Image(label="Graham-processed image (model input)",
                                       height=260)
                gradcam_out = gr.Image(label="GradCAM saliency (lesion regions)",
                                       height=260)
            prob_out = gr.Plot(label="Grade probability distribution")

    # Full clinical report
    with gr.Accordion("📋 Full Clinical Report", open=False):
        summary_out = gr.Markdown()

    run_btn.click(
        fn=predict,
        inputs=inp,
        outputs=[graham_out, gradcam_out, prob_out, alert_out, summary_out],
    )

    gr.HTML("""
      <div style='text-align:center; color:#94a3b8; font-size:0.82rem; margin-top:1.5rem;'>
        Model: RETFound-Green (vit_small_patch14_reg4_dinov2) fine-tuned on APTOS 2019 &nbsp;|&nbsp;
        GradCAM via last transformer block gradients &nbsp;|&nbsp;
        Preprocessing: Ben Graham illumination normalisation &nbsp;|&nbsp;
        Kappa: 0.9087
      </div>
    """)

if __name__ == "__main__":
    demo.launch()
