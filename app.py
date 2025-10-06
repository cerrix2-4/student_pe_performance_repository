from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
import traceback
import os

app = Flask(__name__)
CORS(app)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "modello")
MODEL_PATH = os.path.join(MODELS_DIR, "random_forest_model.pkl")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")
LABEL_ENCODERS_PATH = os.path.join(MODELS_DIR, "label_encoders.pkl")

# Caricamento modelli
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise SystemExit(f"Errore caricamento modello: {MODEL_PATH}\n{e}")

try:
    scaler = joblib.load(SCALER_PATH)
except Exception as e:
    raise SystemExit(f"Errore caricamento scaler: {SCALER_PATH}\n{e}")

try:
    label_encoders = joblib.load(LABEL_ENCODERS_PATH)
except Exception as e:
    raise SystemExit(f"Errore caricamento label_encoders: {LABEL_ENCODERS_PATH}\n{e}")

def safe_transform_column(col_series: pd.Series, encoder) -> pd.Series:
    transformed = []
    for v in col_series:
        try:
            transformed.append(int(encoder.transform([v])[0]))
        except Exception:
            transformed.append(-1)
    return pd.Series(transformed, index=col_series.index)

@app.get("/health")
def health():
    return jsonify({
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None,
        "label_encoders_keys": list(label_encoders.keys())
    })

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Payload non valido"}), 400

        df = pd.DataFrame([data])

        for col, encoder in label_encoders.items():
            if col == "Performance": continue
            df[col] = safe_transform_column(df[col], encoder) if col in df.columns else -1

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        expected_n = getattr(scaler, "n_features_in_", None)

        if expected_n is not None and expected_n != len(numeric_cols):
            X_num = np.zeros((1, expected_n))
            for i, col in enumerate(numeric_cols):
                if i >= expected_n: break
                val = df[col].iloc[0]
                try: X_num[0, i] = float(val)
                except: X_num[0, i] = 0.0
            X_scaled = scaler.transform(X_num)
            df_scaled = pd.DataFrame(X_scaled, columns=[f"num_{i}" for i in range(expected_n)])
            X_for_model = df_scaled.values
        else:
            if len(numeric_cols) == 0:
                return jsonify({"error": "Nessuna feature numerica trovata"}), 400
            X_scaled = scaler.transform(df[numeric_cols].astype(float).values)
            df[numeric_cols] = pd.DataFrame(X_scaled, columns=numeric_cols)
            X_for_model = df

        y_pred = model.predict(X_for_model)
        y_proba = model.predict_proba(X_for_model)
        pred_raw = y_pred[0]
        proba_raw = y_proba[0]

        if "Performance" in label_encoders:
            target_encoder = label_encoders["Performance"]
            try:
                decoded_classes = target_encoder.inverse_transform(model.classes_)
                prediction = target_encoder.inverse_transform([int(pred_raw)])[0]
                prob_map = {str(decoded_classes[i]): float(proba_raw[i]) for i in range(len(proba_raw))}
            except:
                prediction = str(pred_raw)
                prob_map = {str(model.classes_[i]): float(proba_raw[i]) for i in range(len(proba_raw))}
        else:
            prediction = str(pred_raw)
            prob_map = {str(model.classes_[i]): float(proba_raw[i]) for i in range(len(proba_raw))}

        return jsonify({"prediction": prediction, "probabilities": prob_map})

    except Exception as e:
        return jsonify({"error": str(e), "trace": traceback.format_exc()}), 500

@app.route("/")
def index():
    return render_template("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
