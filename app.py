from flask import Flask, jsonify

app = Flask(__name__)


@app.get("/")
def home():
    return jsonify({"message": "Welcome to Label Lens"})


if __name__ == "__main__":
    app.run(debug=True)