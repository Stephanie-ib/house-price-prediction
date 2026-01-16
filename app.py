from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load trained model
model = load_model("model.h5")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        bedrooms = float(request.form["bedrooms"])
        bathrooms = float(request.form["bathrooms"])
        size = float(request.form["size"])

        input_data = np.array([[bedrooms, bathrooms, size]])
        predicted_price = model.predict(input_data)

        prediction = round(predicted_price[0][0], 2)

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run()
