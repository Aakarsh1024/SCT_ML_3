import os
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template
from sklearn.svm import SVC

from features import load_and_preprocess_image, extract_features

app = Flask(__name__)

# Directory paths
DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "cats_and_dogs_filtered")
TRAIN_DIR = os.path.join(DATA_DIR, "train")

# Global state to keep the trained model in memory
model_state = {
    'model': None,
    'feature_type': None,
    'resolution': None,
    'is_trained': False,
    'classes': ['cat', 'dog'] # 0: cat, 1: dog
}

# Ensure directories exist
os.makedirs(os.path.join(app.root_path, 'templates'), exist_ok=True)
os.makedirs(os.path.join(app.root_path, 'static'), exist_ok=True)

def auto_train_on_startup():
    """Trains the SVM classifier automatically on startup with optimal hyperparameters."""
    global model_state
    
    print("Auto-training SVM model on startup...")
    
    # Best-performing settings from dashboard validation
    kernel = 'rbf'
    c_val = 1.0
    feature_type = 'combined' # HOG + HSV Color Histogram
    resolution = 64
    train_size = 500 # Images per class (1000 total)
    
    train_cats_dir = os.path.join(TRAIN_DIR, "cats")
    train_dogs_dir = os.path.join(TRAIN_DIR, "dogs")
    
    if not os.path.exists(train_cats_dir) or not os.path.exists(train_dogs_dir):
        print(f"Error: Training dataset directory not found at {DATA_DIR}.")
        print("Please run 'python download_data.py' to download and extract dataset.")
        return
        
    train_cat_files = [os.path.join(train_cats_dir, f) for f in os.listdir(train_cats_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:train_size]
    train_dog_files = [os.path.join(train_dogs_dir, f) for f in os.listdir(train_dogs_dir) if f.endswith(('.jpg', '.jpeg', '.png'))][:train_size]
    
    print(f"Loading {len(train_cat_files)} cats and {len(train_dog_files)} dogs training images...")
    
    X_train = []
    y_train = []
    
    # Process cats (label 0)
    for f in train_cat_files:
        img = load_and_preprocess_image(f, resolution)
        if img is not None:
            feat = extract_features(img, feature_type)
            X_train.append(feat)
            y_train.append(0)
            
    # Process dogs (label 1)
    for f in train_dog_files:
        img = load_and_preprocess_image(f, resolution)
        if img is not None:
            feat = extract_features(img, feature_type)
            X_train.append(feat)
            y_train.append(1)
            
    X_train = np.array(X_train)
    y_train = np.array(y_train)
    
    print(f"Features shape: {X_train.shape}. Fitting Support Vector Classifier...")
    
    # Fit SVC
    model = SVC(kernel=kernel, C=c_val, probability=True, random_state=42)
    model.fit(X_train, y_train)
    
    # Save model state
    model_state = {
        'model': model,
        'feature_type': feature_type,
        'resolution': resolution,
        'is_trained': True,
        'classes': ['cat', 'dog']
    }
    
    print("Auto-training complete. SVM Classifier is ready!")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predicts Cat vs Dog for an uploaded image file."""
    global model_state
    
    if not model_state['is_trained']:
        return jsonify({'error': 'SVM model is not trained. Check server startup logs.'}), 500

    img = None
    
    # Handle uploaded file
    if 'file' in request.files:
        file = request.files['file']
        if file.filename != '':
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
    if img is None:
        return jsonify({'error': 'No image uploaded or invalid file format.'}), 400
        
    # Resize to the trained model's resolution
    res = model_state['resolution']
    img_resized = cv2.resize(img, (res, res))
    
    # Extract features matching the model's feature type
    feat_type = model_state['feature_type']
    features = extract_features(img_resized, feat_type)
    
    # Run prediction
    model = model_state['model']
    features_reshaped = features.reshape(1, -1)
    
    pred_label_idx = int(model.predict(features_reshaped)[0])
    pred_class = model_state['classes'][pred_label_idx]
    
    # Calculate probability/confidence score
    probs = model.predict_proba(features_reshaped)[0]
    confidence = float(probs[pred_label_idx])
    
    return jsonify({
        'predicted_class': pred_class,
        'confidence': confidence
    })

# Train automatically on server startup
auto_train_on_startup()

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001, debug=True)
