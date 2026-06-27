from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sqlite3

app = Flask(__name__)

faq_data = {
    "What is Python?": "Python is a programming language.",
    "What is AI?": "AI stands for Artificial Intelligence.",
    "What is Machine Learning?": "Machine Learning is a subset of AI.",
    "What is Flask?": "Flask is a Python web framework.",
    "How are you?": "I am fine. Thank you!"
}

questions = list(faq_data.keys())
answers = list(faq_data.values())

vectorizer = TfidfVectorizer()
question_vectors = vectorizer.fit_transform(questions)

def save_chat(user_msg, bot_reply):
    conn = sqlite3.connect("chatbot.db")
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS chats(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_message TEXT,
        bot_reply TEXT
    )
    """)

    cur.execute(
        "INSERT INTO chats(user_message, bot_reply) VALUES (?, ?)",
        (user_msg, bot_reply)
    )

    conn.commit()
    conn.close()

def get_response(user_input):
    user_vector = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vector, question_vectors)

    best_match = similarity.argmax()

    if similarity[0][best_match] > 0.3:
        return answers[best_match]

    return "Sorry, I don't understand your question."

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]

    response = get_response(user_input)

    save_chat(user_input, response)

    return jsonify({"reply": response})

if __name__ == "__main__":
    app.run(debug=True)
