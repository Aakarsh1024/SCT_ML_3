import cv2
import numpy as np
from skimage.feature import hog
import base64

def load_and_preprocess_image(image_path, size=64):
    """Loads an image and resizes it."""
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        return None
    # Resize image
    img_resized = cv2.resize(img, (size, size))
    return img_resized

def get_grayscale_pixels(img):
    """Converts image to grayscale, flattens, and normalizes to 0-1 range."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return gray.flatten() / 255.0

def get_hog_features(img, visualize=False):
    """Extracts HOG features from a BGR image. If visualize, also returns base64 visual."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Run skimage HOG
    if visualize:
        features, hog_image = hog(
            gray, 
            orientations=8, 
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), 
            visualize=True
        )
        # Rescale HOG image intensity for better display
        hog_image_rescaled = np.uint8(np.clip(hog_image * 255, 0, 255))
        _, buffer = cv2.imencode('.png', hog_image_rescaled)
        hog_base64 = base64.b64encode(buffer).decode('utf-8')
        return features, f"data:image/png;base64,{hog_base64}"
    else:
        features = hog(
            gray, 
            orientations=8, 
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2), 
            visualize=False
        )
        return features

def get_color_histogram(img):
    """Extracts HSV color histogram (8 bins for H, 8 for S, 8 for V)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # Hue: [0, 180], Saturation: [0, 255], Value: [0, 255]
    hist_h = cv2.calcHist([hsv], [0], None, [8], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [8], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [8], [0, 256])
    
    # Concatenate and normalize
    hist = np.concatenate([hist_h, hist_s, hist_v]).flatten()
    norm = np.linalg.norm(hist)
    if norm > 0:
        hist = hist / norm
    return hist

def extract_features(img, feature_type='hog'):
    """High level function to extract features based on selected type."""
    if feature_type == 'raw_pixels':
        return get_grayscale_pixels(img)
    elif feature_type == 'color_histogram':
        return get_color_histogram(img)
    elif feature_type == 'hog':
        # Extract features without visualization for training
        return get_hog_features(img, visualize=False)
    elif feature_type == 'combined':
        hog_feat = get_hog_features(img, visualize=False)
        color_feat = get_color_histogram(img)
        return np.concatenate([hog_feat, color_feat])
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")
