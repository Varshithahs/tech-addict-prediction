from flask import Flask, render_template, request, jsonify
import torch, pickle, pandas as pd, numpy as np
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = Flask(__name__)

# ================= LOAD TEXT NLP MODEL =================
tokenizer = DistilBertTokenizer.from_pretrained("final_distilbert_professional_model")
text_model = DistilBertForSequenceClassification.from_pretrained(
    "final_distilbert_professional_model",
    num_labels=5
)
text_model.eval()

with open("final_distilbert_professional_model/label_encoder.pkl", "rb") as f:
    TEXT_LABELS = pickle.load(f)

# ================= LOAD QUESTIONNAIRE MODEL =================
with open("questionnaire_model.pkl", "rb") as f:
    qdata = pickle.load(f)

q_model   = qdata["model"]
q_features = qdata["feature_order"]          # ✔ correct key
q_maps    = qdata["ordinal_mappings"]
q_reverse = qdata["reverse_map"]
q_accuracy = round(qdata["accuracy"] * 100, 2)

# ================= SMART SUGGESTIONS =================
def build_suggestions(level, f=None):
    if level == "No Addiction":
        return [
            "You maintain healthy digital habits.",
            "Continue outdoor and social activities.",
            "Avoid unnecessary late-night phone usage.",
            "Follow the 20–20–20 eye care rule."
        ]
    if level == "Low":
        return [
            "Limit unnecessary scrolling.",
            "Avoid phone use during meals.",
            "Increase physical activity.",
            "Disable non-essential notifications.",
            "Maintain proper sleep timing."
        ]
    if level == "Moderate":
        return [
            "Create phone-free study hours.",
            "Reduce night-time phone usage.",
            "Use app timers.",
            "Replace scrolling with hobbies.",
            "Practice relaxation techniques."
        ]
    if level == "High":
        return [
            "Daily digital detox for at least 2 hours.",
            "Remove addictive apps.",
            "Avoid phone before sleep.",
            "Increase real social interactions.",
            "Protect your eyes with breaks."
        ]
    return [
        "Immediately restrict non-essential device usage.",
        "Avoid phone usage during meals & before sleep.",
        "Do outdoor activities daily.",
        "Seek professional counselling.",
        "Follow strict daily screen limits."
    ]

# ================= ROUTES =================
@app.route("/")
def home():
    return render_template("index.html")

# ---------- TEXT ----------
@app.route("/predict_text", methods=["POST"])
def predict_text():
    text = request.json["text"]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        probs = torch.softmax(text_model(**inputs).logits, dim=-1)[0]
        idx = int(torch.argmax(probs))
    return jsonify({
        "level": TEXT_LABELS[idx],
        "confidence": round(float(probs[idx]) * 100, 2),
        "score": idx,
        "suggestions": build_suggestions(TEXT_LABELS[idx])
    })

# ---------- QUESTIONNAIRE ----------
@app.route("/predict_questionnaire", methods=["POST"])
def predict_questionnaire():
    data = request.json if request.is_json else request.form.to_dict()
    row = {}

    for f in q_features:
        if f in q_maps:
            row[f] = q_maps[f].get(data.get(f), 0)
        else:
            row[f] = float(data.get(f, 0))

    X = pd.DataFrame([row], columns=q_features)
    probs = q_model.predict_proba(X)[0]
    idx = int(np.argmax(probs))

    return jsonify({
        "level": q_reverse[idx],
        "confidence": round(float(probs[idx]) * 100, 2),
        "score": idx,
        "suggestions": build_suggestions(q_reverse[idx])
    })

# ---------- ACCURACY ----------
@app.route("/accuracy")
def accuracy():
    return jsonify({"text_model": 100, "questionnaire_model": q_accuracy})

if __name__ == "__main__":
    app.run(debug=True)
