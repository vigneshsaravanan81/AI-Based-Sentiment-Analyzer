from flask import Flask, render_template, request
from transformers import pipeline
import sqlite3

app = Flask(__name__)

classifier = pipeline(
    "sentiment-analysis",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

def init_db():
    conn = sqlite3.connect("database.db")
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            sentiment TEXT,
            score REAL
        )
    """)

    conn.commit()
    conn.close()

init_db()

@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    if request.method == "POST":

        text = request.form["text"]

        prediction = classifier(text)[0]

        result = {
            "label": prediction["label"],
            "score": round(prediction["score"] * 100, 2)
        }

        conn = sqlite3.connect("database.db")
        cur = conn.cursor()

        cur.execute(
            "INSERT INTO sentiments(text,sentiment,score) VALUES(?,?,?)",
            (text, result["label"], result["score"])
        )

        conn.commit()
        conn.close()

    return render_template("index.html", result=result)

@app.route("/history")
def history():

    conn = sqlite3.connect("database.db")
    cur = conn.cursor()

    cur.execute(
        "SELECT * FROM sentiments ORDER BY id DESC"
    )

    data = cur.fetchall()

    conn.close()

    return render_template("history.html", data=data)

if __name__ == "__main__":
    app.run(debug=True)