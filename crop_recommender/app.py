# app.py
import os
from flask import Flask, render_template, request, redirect, url_for, flash, send_file
import joblib
import pandas as pd
from utils import fetch_weather, prepare_features, load_dataset   # ✅ Correct import
from io import BytesIO
import csv

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET", "devsecret")
MODEL_PATH = "models/model.pkl"

# =========================================================
# Load the trained model
# =========================================================
def load_model():
    """Load the trained ML model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("❌ Model not found. Train the model first.")
    print("✅ Model loaded successfully.")
    return joblib.load(MODEL_PATH)


# =========================================================
# Home Page / Crop Prediction
# =========================================================
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # 🧩 Step 1: Read user inputs
        try:
            N = float(request.form["N"])
            P = float(request.form["P"])
            K = float(request.form["K"])
            ph = float(request.form["ph"])
            location = request.form.get("location", "")
        except Exception:
            flash("⚠️ Please enter valid numeric values for N, P, K, and pH.")
            return redirect(url_for("index"))

        # 🔒 EXTRA VALIDATION: no negative values, valid pH range
        if N < 0 or P < 0 or K < 0 or ph < 0 or ph > 14:
            flash("⚠️ Please enter non-negative values for N, P, K and pH between 0 and 14.")
            return redirect(url_for("index"))

        # 🧩 Step 2: Fetch weather data
        weather = {"temperature": 25, "humidity": 60, "rainfall": 100}
        if location:
            try:
                weather = fetch_weather(location)
            except Exception as e:
                flash(f"⚠️ Weather fetch failed: {e}. Using default values.")

        # 🧩 Step 3: Prepare model input
        X_input = [[
            N, P, K,
            weather["temperature"],
            weather["humidity"],
            ph,
            weather["rainfall"]
        ]]

        # 🧩 Step 4: Load model and predict crops
        try:
            model = load_model()
            proba = model.predict_proba(X_input)[0]
            classes = model.classes_

            # Sort top 3 predicted crops by confidence
            proba_classes = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
            top = proba_classes[:3]
            results = [{"crop": c, "confidence": round(float(p) * 100, 2)} for c, p in top]
        except Exception as e:
            flash(f"❌ Prediction failed: {e}")
            return redirect(url_for("index"))

        # 🧩 Step 5: Save this prediction session
        try:
            session_row = {
                "N": N,
                "P": P,
                "K": K,
                "temperature": weather["temperature"],
                "humidity": weather["humidity"],
                "ph": ph,
                "rainfall": weather["rainfall"],
                "recommendation": results[0]["crop"]
            }
            sessions_file = "data/sessions.csv"
            df_row = pd.DataFrame([session_row])
            if not os.path.exists(sessions_file):
                df_row.to_csv(sessions_file, index=False)
            else:
                df_row.to_csv(sessions_file, mode="a", header=False, index=False)
        except Exception as e:
            print(f"⚠️ Session logging failed: {e}")

        return render_template("result.html", results=results, inputs=session_row)

    return render_template("index.html")


# =========================================================
# Admin Panel
# =========================================================
ADMIN_PASS = os.getenv("ADMIN_PASS", "admin123")

@app.route("/admin", methods=["GET", "POST"])
def admin():
    """Admin route for dataset upload or model retraining."""
    if request.method == "POST":
        password = request.form.get("password")
        if password != ADMIN_PASS:
            flash("❌ Invalid password")
            return redirect(url_for("admin"))

        # ✅ Upload new dataset
        if "dataset" in request.files:
            file = request.files["dataset"]
            if file.filename != "":
                path = os.path.join("data", file.filename)
                file.save(path)
                flash(f"✅ Dataset uploaded successfully to {path}.")
                return redirect(url_for("admin"))

        # ✅ Retrain model
        if request.form.get("action") == "retrain":
            data_path = os.path.join("data", "crop_data.csv")
            if not os.path.exists(data_path):
                flash("❌ No crop_data.csv found in data/ to retrain.")
                return redirect(url_for("admin"))

            from train_model import train_and_save
            train_and_save(data_path)
            flash("✅ Model retrained and saved successfully.")
            return redirect(url_for("admin"))

    return render_template("admin.html")


# =========================================================
# Download Prediction History
# =========================================================
@app.route("/download_sessions")
def download_sessions():
    """Download user prediction sessions."""
    sfile = "data/sessions.csv"
    if not os.path.exists(sfile):
        flash("⚠️ No session data available.")
        return redirect(url_for("index"))
    return send_file(sfile, as_attachment=True)


# =========================================================
# Run the Flask App
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)
