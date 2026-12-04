import os
from functools import lru_cache

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LABELS = ["billing", "bike_fault", "station", "account"]
MODEL = os.environ.get("MODEL", "model")


@lru_cache(maxsize=1)
def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL)
    model.eval()
    return tok, model


def classify(text):
    if not text or not text.strip():
        return {}, "Please type a message first."
    tok, model = load()
    enc = tok(text, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits, dim=-1)[0]
    return {name: float(p) for name, p in zip(LABELS, probs, strict=True)}, ""


demo = gr.Interface(
    fn=classify,
    inputs=gr.Textbox(lines=3, label="Support message"),
    outputs=[gr.Label(num_top_classes=4, label="Queue scores"), gr.Markdown()],
    title="Lakeshore Ticket Sorter",
)

if __name__ == "__main__":
    demo.launch()
