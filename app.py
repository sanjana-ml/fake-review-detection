from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

model = pickle.load(open("models/model.pkl", "rb"))
vectorizer = pickle.load(open("models/vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return "Fake Review Detection API Running"

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["review"]

    vec = vectorizer.transform([data])
    result = model.predict(vec)[0]

    output = "Real Review" if result == 1 else "Fake Review"

    return jsonify({"prediction": output})

if __name__ == "__main__":
    app.run(debug=True)