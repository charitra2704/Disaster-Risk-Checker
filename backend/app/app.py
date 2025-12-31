from flask import Flask, render_template, request, jsonify
import pandas as pd
from geopy.distance import geodesic
import pymysql
import traceback
import joblib
import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import register_keras_serializable

# FIX: Correct template folder path
app = Flask(__name__, template_folder='../../frontend/templates')

# FIX: Correct relative paths for artifacts
scaler = joblib.load('../model/models/artifacts/scaler.pkl')
label_encoder = joblib.load('../model/models/artifacts/label_encoder.pkl')

# FIX: Correct paths for ML models
bagging_model = joblib.load('../model/models/ml/bagging_model.pkl')
boosting_model = joblib.load('../model/models/ml/boosting_model.pkl')
voting_model = joblib.load('../model/models/ml/voting_model.pkl')

# Custom loss function
@register_keras_serializable()
def weighted_binary_crossentropy(y_true, y_pred):
    weights = tf.constant([0.7, 0.3])
    bce = K.binary_crossentropy(y_true, y_pred)
    weight_vector = y_true * weights[1] + (1 - y_true) * weights[0]
    return bce * weight_vector

# FIX: Correct DL model paths
custom_objects = {'weighted_binary_crossentropy': weighted_binary_crossentropy}
gru_model = load_model('../model/models/dl/GRU.keras', custom_objects=custom_objects)
lstm_model = load_model('../model/models/dl/LSTM.keras', custom_objects=custom_objects)
cnn_model = load_model('../model/models/dl/CNN.keras', custom_objects=custom_objects)

# MySQL connection
DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': 'DataBase2717',
    'database': 'disaster_risk'
}

def get_nearest_segments(lat, lon, top_n=3):
    conn = pymysql.connect(**DB_CONFIG)
    df = pd.read_sql("SELECT * FROM historical_segments", conn)
    conn.close()
    df['distance'] = df.apply(lambda row: geodesic((lat, lon), (row['latitude'], row['longitude'])).km, axis=1)
    return df.nsmallest(top_n, 'distance')

# ------------------- Preparedness Actions -------------------
preparedness_dict = {
    "monitor": [
        "Stay alert for updates",
        "Follow local weather alerts",
        "Keep emergency kit ready"
    ],
    "low_lying": [
        "Avoid flood-prone areas",
        "Keep sandbags ready",
        "Identify safe evacuation routes"
    ],
    "Other": [
        "Stay aware of local alerts",
        "Prepare emergency supplies"
    ],
    "extreme_rain_history": [
        "Avoid outdoor travel",
        "Monitor rainfall updates",
        "Secure loose objects around home"
    ],
    "sparse_drainage": [
        "Avoid streets prone to waterlogging",
        "Report blocked drains",
        "Keep drainage equipment ready"
    ],
    "ponding_hotspot|low_lying": [
        "Avoid affected areas",
        "Have alternative travel routes",
        "Stay informed through alerts"
    ],
    "ponding_hotspot|extreme_rain_history|low_lying": [
        "Evacuate if advised",
        "Move valuables to higher ground",
        "Avoid waterlogged roads"
    ],
    "low_lying|sparse_drainage": [
        "Check drainage around property",
        "Avoid flood-prone streets",
        "Stay alert for sudden waterlogging"
    ],
    "extreme_rain_history|low_lying": [
        "Follow local advisories",
        "Avoid low-lying areas",
        "Keep emergency kit ready"
    ],
    "ponding_hotspot|extreme_rain_history": [
        "Monitor water levels",
        "Avoid affected areas",
        "Follow evacuation orders"
    ],
    "ponding_hotspot|low_lying|sparse_drainage": [
        "Move to safe locations",
        "Avoid travel",
        "Report waterlogged areas"
    ]
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['GET'])
def predict():
    try:
        lat = float(request.args.get('lat'))
        lon = float(request.args.get('lon'))
        model_type = request.args.get('model_type')
        model_name = request.args.get('model_name')

        nearest_segments = get_nearest_segments(lat, lon, top_n=3)
        avg_features = nearest_segments[['elevation_m', 'drainage_density_km_per_km2',
                                         'storm_drain_proximity_m', 'historical_rainfall_intensity_mm_hr']].mean().tolist()
        input_features = [lat, lon] + avg_features

        # ------------------- ML Prediction -------------------
        if model_type == 'ml':
            features_scaled = scaler.transform([input_features])

            if model_name == 'bagging':
                pred = bagging_model.predict(features_scaled)[0]
            elif model_name == 'boosting':
                pred = boosting_model.predict(features_scaled)[0]
            elif model_name == 'voting':
                pred = voting_model.predict(features_scaled)[0]
            elif model_name == 'combined_ml':
                preds = [
                    bagging_model.predict(features_scaled)[0],
                    boosting_model.predict(features_scaled)[0],
                    voting_model.predict(features_scaled)[0]
                ]
                pred = max(set(preds), key=preds.count)
            else:
                return jsonify({'error': 'Invalid ML model name'}), 400

        # ------------------- DL Prediction -------------------
        elif model_type == 'dl':
            features_array = np.array([input_features])
            features_array = features_array.reshape((features_array.shape[0], features_array.shape[1], 1))

            if model_name == 'gru':
                probs = gru_model.predict(features_array)
                pred = np.argmax(probs, axis=1)[0]
            elif model_name == 'lstm':
                probs = lstm_model.predict(features_array)
                pred = np.argmax(probs, axis=1)[0]
            elif model_name == 'cnn':
                probs = cnn_model.predict(features_array)
                pred = np.argmax(probs, axis=1)[0]
            elif model_name == 'combined_dl':
                gru_probs = gru_model.predict(features_array)
                lstm_probs = lstm_model.predict(features_array)
                cnn_probs = cnn_model.predict(features_array)
                avg_probs = (gru_probs + lstm_probs + cnn_probs) / 3
                pred = np.argmax(avg_probs, axis=1)[0]
            else:
                return jsonify({'error': 'Invalid DL model name'}), 400
        else:
            return jsonify({'error': 'Invalid model type'}), 400

        risk_level = label_encoder.inverse_transform([pred])[0]
        preparedness_actions = preparedness_dict.get(risk_level, ["Follow general safety protocols"])

        reason_info = []
        for _, row in nearest_segments.iterrows():
            reason_info.append({
                'city_name': str(row['city_name']),
                'admin_ward': str(row['admin_ward']),
                'distance_km': round(float(row['distance']), 2),
                'historical_rainfall_mm_hr': round(float(row['historical_rainfall_intensity_mm_hr']), 2),
                'risk_label': str(row['risk_labels'])
            })

        return jsonify({
            'risk_level': str(risk_level),
            'reason_info': reason_info,
            'preparedness_actions': preparedness_actions,
            'message': 'Risk prediction based on top 3 nearest historical segments and selected model'
        })

    except Exception as e:
        print(f"Error in /predict:\n{traceback.format_exc()}")
        return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(debug=True)
