from flask import Flask, render_template, request
import pickle
import re

# Load trained files
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text

@app.route("/", methods=["GET", "POST"])
def index():
    result = ""

    if request.method == "POST":
        message = request.form["message"]
        cleaned = clean_text(message)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)

        result = "🔴 Spam Message" if prediction[0] == 1 else "🟢 Not Spam"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
