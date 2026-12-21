import os
import cv2
import numpy as np
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model("model/currency_model.h5")
IMAGE_SIZE = 128

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    pred = float(model.predict(img)[0][0])
    if pred >= 0.5:
        return "Real", round(pred * 100, 2)
    else:
        return "Fake", round((1 - pred) * 100, 2)

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("image")
        if file and file.filename != "":
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)
            label, conf = predict_image(path)
            return render_template("index.html", prediction=label, confidence=conf, image=path)
    return render_template("index.html", prediction=None)

if __name__ == "__main__":
    app.run(debug=True)