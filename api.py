from flask import Flask, request, jsonify, send_file, render_template
import re
import nltk
from io import BytesIO
import matplotlib.pyplot as plt
import pandas as pd
import pickle
import base64
from flask_cors import CORS

from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Download stopwords once
nltk.download("stopwords")

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Load stopwords
STOPWORDS = set(stopwords.words("english"))

# Landing page route
@app.route("/", methods=["GET"])
def home():
    return render_template("landing.html")

# Health check route
@app.route("/test", methods=["GET"])
def test():
    return "Test request received successfully. Service is running."

# Main prediction route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Load ML models
        predictor = pickle.load(open("Models/model_xgb.pkl", "rb"))
        scaler = pickle.load(open("Models/scaler.pkl", "rb"))
        cv = pickle.load(open("Models/countVectorizer.pkl", "rb"))

        # Bulk CSV file prediction
        if "file" in request.files:
            file = request.files["file"]
            data = pd.read_csv(file)

            predictions, graph = bulk_prediction(predictor, scaler, cv, data)

            response = send_file(
                predictions,
                mimetype="text/csv",
                as_attachment=True,
                download_name="Predictions.csv",
            )

            response.headers["X-Graph-Exists"] = "true"
            response.headers["X-Graph-Data"] = base64.b64encode(
                graph.getbuffer()
            ).decode("ascii")

            return response

        # Single text prediction
        elif request.is_json and "text" in request.json:
            text_input = request.json["text"]
            result = single_prediction(predictor, scaler, cv, text_input)
            return jsonify({"prediction": result})

        else:
            return jsonify({"error": "No valid input provided."}), 400

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Single sentence prediction
def single_prediction(predictor, scaler, cv, text_input):
    stemmer = PorterStemmer()
    review = re.sub("[^a-zA-Z]", " ", text_input)
    review = review.lower().split()
    review = [stemmer.stem(word) for word in review if word not in STOPWORDS]
    review = " ".join(review)

    X = cv.transform([review]).toarray()
    X_scaled = scaler.transform(X)

    # DEBUG PRINT
    proba = predictor.predict_proba(X_scaled)[0]
    print(f"Prediction probabilities: {proba}")

    prediction = proba.argmax()
    return "Positive" if prediction == 1 else "Negative"


# Bulk prediction from CSV
def bulk_prediction(predictor, scaler, cv, data):
    stemmer = PorterStemmer()
    corpus = []

    for text in data["Sentence"]:
        review = re.sub("[^a-zA-Z]", " ", text)
        review = review.lower().split()
        review = [stemmer.stem(word) for word in review if word not in STOPWORDS]
        corpus.append(" ".join(review))

    X = cv.transform(corpus).toarray()
    X_scaled = scaler.transform(X)
    predictions = predictor.predict_proba(X_scaled).argmax(axis=1)
    predictions = list(map(sentiment_mapping, predictions))

    data["Predicted Sentiment"] = predictions
    predictions_csv = BytesIO()
    data.to_csv(predictions_csv, index=False)
    predictions_csv.seek(0)

    graph = generate_pie_chart(data)

    return predictions_csv, graph


# Sentiment label mapping
def sentiment_mapping(label):
    return "Positive" if label == 1 else "Negative"


# Generate pie chart of results
def generate_pie_chart(data):
    fig = plt.figure(figsize=(5, 5))
    tags = data["Predicted Sentiment"].value_counts()
    colors = ("green", "red")
    explode = (0.01, 0.01)
    wp = {"linewidth": 1, "edgecolor": "black"}

    tags.plot(
        kind="pie",
        autopct="%1.1f%%",
        shadow=True,
        colors=colors,
        startangle=90,
        wedgeprops=wp,
        explode=explode,
        title="Sentiment Distribution",
        ylabel="",
        xlabel=""
    )

    graph = BytesIO()
    plt.savefig(graph, format="png")
    plt.close()

    return graph


# Run the app
if __name__ == "__main__":
    app.run(port=5000, debug=True)
