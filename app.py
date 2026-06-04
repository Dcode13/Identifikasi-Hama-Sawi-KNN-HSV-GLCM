import os
import cv2
import numpy as np
import joblib
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename
from skimage.feature import graycomatrix, graycoprops

app = Flask(__name__)

# Konfigurasi
UPLOAD_FOLDER = 'static/uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- LOAD MODEL ---
try:
    model = joblib.load('model/knn_sawi_K3_distance.pkl')
    scaler = joblib.load('model/scaler_sawi.pkl')
    print("✅ Model & Scaler dimuat.")
except Exception as e:
    print(f"❌ Error load model: {e}")

# --- FUNGSI 1: VALIDASI GAMBAR (PENTING!) ---
def is_valid_leaf(image):
    """
    Mengecek apakah gambar memiliki unsur hijau yang cukup.
    Jika hijau kurang dari 15%, anggap bukan daun sawi.
    """
    # Konversi ke HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    
    # Rentang warna hijau (Hue 35-85)
    # Anda bisa sesuaikan ini jika daun sawi agak kekuningan
    lower_green = np.array([30, 40, 40]) 
    upper_green = np.array([90, 255, 255])
    
    # Buat mask (area yang berwarna hijau)
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    # Hitung persentase piksel hijau
    green_pixels = np.count_nonzero(mask)
    total_pixels = image.shape[0] * image.shape[1]
    green_ratio = green_pixels / total_pixels
    
    print(f"DEBUG: Rasio Hijau = {green_ratio:.2f}") # Cek di terminal
    
    # Jika elemen hijau kurang dari 15% (0.15), tolak gambar
    if green_ratio < 0.15:
        return False
    return True

# --- FUNGSI 2: EKSTRAKSI FITUR (Sesuai kode Anda) ---
def extract_hsv_features(image):
    hsv_image = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    h, s, v = hsv_image[:,:,0], hsv_image[:,:,1], hsv_image[:,:,2]
    return [np.mean(h), np.mean(s), np.mean(v), np.std(h), np.std(s), np.std(v)]

def extract_glcm_features(image):
    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray_image, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                        levels=256, symmetric=True, normed=True)
    contrast = np.mean(graycoprops(glcm, 'contrast'))
    homogeneity = np.mean(graycoprops(glcm, 'homogeneity'))
    energy = np.mean(graycoprops(glcm, 'energy'))
    correlation = np.mean(graycoprops(glcm, 'correlation'))
    return [contrast, homogeneity, energy, correlation]

# --- ROUTE ---
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    image_url = None
    error = None
    status_class = "primary" # Untuk warna styling (opsional)

    if request.method == 'POST':
        if 'file' not in request.files: return render_template('index.html', error="No file")
        file = request.files['file']
        if file.filename == '': return render_template('index.html', error="Nama file kosong")

        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            image_url = os.path.join('static/uploads', filename)

            try:
                # Baca gambar
                img = cv2.imread(filepath)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img, (128, 128))

                # --- STEP 1: CEK VALIDITAS (FITUR BARU) ---
                if not is_valid_leaf(img_resized):
                    # Jika gagal validasi hijau
                    prediction = "OBJEK TIDAK DIKENAL"
                    error = "Gambar tidak terdeteksi sebagai daun sawi."
                    status_class = "danger" # Warna merah/gelap
                
                else:
                    # --- STEP 2: LANJUT PREDIKSI JIKA VALID ---
                    hsv_feats = extract_hsv_features(img_resized)
                    glcm_feats = extract_glcm_features(img_resized)
                    combined_features = np.array(hsv_feats + glcm_feats).reshape(1, -1)
                    
                    features_scaled = scaler.transform(combined_features)
                    
                    pred_label = model.predict(features_scaled)[0]
                    pred_proba = model.predict_proba(features_scaled)[0]

                    # Logika Label (Sesuaikan dengan dataset Anda: 0/1 atau string)
                    if pred_label == 0 or pred_label == 'Sehat':
                        prediction = "TANAMAN SEHAT"
                        status_class = "success"
                        confidence = round(pred_proba[0] * 100, 2)
                    else:
                        prediction = "TERINDIKASI HAMA/PENYAKIT"
                        status_class = "warning"
                        # Ambil probabilitas tertinggi
                        confidence = round(np.max(pred_proba) * 100, 2)

            except Exception as e:
                error = f"Error processing: {e}"

    return render_template('index.html', 
                           prediction=prediction, 
                           confidence=confidence, 
                           image_url=image_url, 
                           error=error,
                           status_class=status_class)

if __name__ == '__main__':
    app.run(debug=True)