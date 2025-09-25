from flask import Flask, render_template, request
import requests

app = Flask(__name__)

# FastAPI server URL
FASTAPI_URL = "http://127.0.0.1:6060"   # change if hosted elsewhere


@app.route("/", methods=["GET", "POST"])
def home():
    summary = None
    if request.method == "POST":
        text = request.form.get("text")
        max_len = int(request.form.get("max_len", 130))
        min_len = int(request.form.get("min_len", 30))

        # Call FastAPI summarizer endpoint
        response = requests.post(
            f"{FASTAPI_URL}/summarize",
            json={"text": text, "max_len": max_len, "min_len": min_len}
        )

        if response.status_code == 200:
            summary = response.json().get("summary")

    return render_template("index.html", summary=summary)


@app.route("/batch", methods=["GET", "POST"])
def batch():
    summaries = None
    if request.method == "POST":
        texts = request.form.get("texts").split("\n")  # each line = separate doc
        max_len = int(request.form.get("max_len", 130))
        min_len = int(request.form.get("min_len", 30))

        # Call FastAPI batch summarizer endpoint
        response = requests.post(
            f"{FASTAPI_URL}/batch_summarize",
            json={"texts": texts, "max_len": max_len, "min_len": min_len}
        )

        if response.status_code == 200:
            summaries = response.json().get("summaries")

    return render_template("batch.html", summaries=summaries)


if __name__ == "__main__":
    app.run(debug=True, port=5000)
