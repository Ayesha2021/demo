import base64
import io
import os
from typing import List, Tuple
from PIL import Image
from flask import Flask, request, render_template_string
import torch
import torchvision.transforms as T
from torchvision.models import resnet18, ResNet18_Weights


device = "cuda" if torch.cuda.is_available() else "cpu"
weights = ResNet18_Weights.IMAGENET1K_V1
model = resnet18(weights=weights).eval().to(device)
categories: List[str] = weights.meta["categories"]
# torchvision's standard preprocessing pipeline for these weights
preprocess = weights.transforms()


def predict_pil(img: Image.Image) -> List[Tuple[str, float]]:
    # preprocess returns tensor [1,C,H,W]
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        top5 = torch.topk(probs, k=5)
    return [(categories[i], float(probs[i])) for i in top5.indices]


infer = predict_pil

# preprocess returns tensor [1,C,H,W]


# --------------------- Flask UI ---------------------
HTML = """
<!doctype html>
<html>
  <head>
    <meta charset="utf-8"/>
    <title>Image Classification Demo · {{ backend }}</title>
    <style>
      body { font-family: system-ui, sans-serif; margin: 2rem; }
      .card { max-width: 680px; padding: 1.25rem; border: 1px solid #e5e7eb; border-radius: 12px; box-shadow: 0 10px 20px rgba(0,0,0,0.05);}
      .btn { padding: 0.6rem 1rem; border: 0; background: #111827; color: white; border-radius: 8px; cursor: pointer;}
      table { border-collapse: collapse; width: 100%; margin-top: 1rem; }
      th, td { text-align: left; padding: 8px; border-bottom: 1px solid #e5e7eb; }
      .footer { margin-top: 1rem; color: #6b7280; font-size: 0.9rem; }
      img.preview { max-width: 320px; max-height: 320px; display: block; margin-top: 1rem; border-radius: 10px; }
    </style>
  </head>
  <body>
    <div class="card">
      <h2>Image Classification ({{ backend }})</h2>
      <form method="POST" action="/predict" enctype="multipart/form-data">
        <input type="file" name="image" accept="image/*" required>
        <button class="btn" type="submit">Predict</button>
      </form>
      {% if filename %}
        <img class="preview" src="data:image/jpeg;base64,{{ b64 }}" alt="preview"/>
        <h3>Top-5 Predictions</h3>
        <table>
          <tr><th>Class</th><th>Probability</th></tr>
          {% for (label, prob) in preds %}
            <tr><td>{{ label }}</td><td>{{ "{:.2f}%".format(prob*100) }}</td></tr>
          {% endfor %}
        </table>
      {% endif %}
     
    </div>
  </body>
</html>
"""

app = Flask(__name__)


def pil_to_b64_jpeg(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML, filename=None, preds=None, b64=None)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return "No file uploaded", 400
    file = request.files["image"]
    if file.filename == "":
        return "Empty filename", 400
    img = Image.open(file.stream).convert("RGB")
    preds = infer(img)  # list[(label, prob)]
    b64 = pil_to_b64_jpeg(img)
    return render_template_string(HTML, filename=file.filename, preds=preds, b64=b64)


if __name__ == "__main__":
    # You can set host="0.0.0.0" if running inside a container and port mapping is used
    app.run(debug=True, host="0.0.0.0", port=int(os.getenv("PORT", "5000")))
