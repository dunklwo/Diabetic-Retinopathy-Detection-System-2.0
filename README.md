 Diabetic Retinopathy Detection System 2.0

Automated DR grading using RETFound-Green Vision Transformer (DINOv2) 
fine-tuned on APTOS 2019 dataset.

 Live Demo
[RetinaScan AI on Hugging Face](https://huggingface.co/spaces/Devwanshi/retinascan)

 Results
| Model | Quadratic Kappa |
|-------|----------------|
| EfficientNetB5 | 0.8881 |
| RETFound-Green ViT | **0.9087** |

 Tech Stack
Python, PyTorch, ViT (DINOv2), timm, OpenCV, Flask, Gradio, Hugging Face Spaces
Files
- `betterpipeline.ipynb` — ViT training pipeline (best model)
- `116inspiredeffnetb5.ipynb` — EfficientNetB5 baseline
- `messidor1.ipynb` — Messidor dataset experiments
- `server.py` — Flask backend for local deployment
- `index.html/style.css/app.js` — Web frontend

Model Weights
Model hosted on Hugging Face (87MB — too large for GitHub):
[Download vit_green_best.pth](https://huggingface.co/spaces/Devwanshi/retinascan)

 Disclaimer
For research purposes only. Not a substitute for clinical diagnosis.
