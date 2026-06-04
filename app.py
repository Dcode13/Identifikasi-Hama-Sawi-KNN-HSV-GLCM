import base64

import cv2
import numpy as np
import joblib
from flask import Flask, request, render_template
from skimage.feature import graycomatrix, graycoprops

app = Flask(__name__)

# ============================================================
#  PARAMETER (HARUS SAMA PERSIS DENGAN NOTEBOOK PELATIHAN)
# ============================================================
IMG_SIZE = 512                 # ukuran resize untuk ekstraksi fitur
MEDIAN_KERNEL = 3              # kernel median filter
USE_SEGMENTATION = True        # segmentasi Otsu
GLCM_ANGLE_RAD = 0.0           # sudut GLCM = 0°

HSV_FEATURES = ['Mean_H', 'Mean_S', 'Mean_V', 'Std_H', 'Std_S', 'Std_V']
GLCM_FEATURES = ['Contrast', 'Dissimilarity', 'Homogeneity', 'Energy', 'Correlation', 'ASM', 'Entropy']
ALL_FEATURES = HSV_FEATURES + GLCM_FEATURES   # 13 fitur

DISPLAY_SIZE = 300             # ukuran gambar visualisasi di web

# --- LOAD MODEL ---
model = None
scaler = None
try:
    model = joblib.load('model/knn_sawi_K9_distance.pkl')
    scaler = joblib.load('model/scaler_sawi.pkl')
    print("[OK] Model & Scaler dimuat.")
except Exception as e:
    print(f"[ERROR] Gagal load model: {e}")


# --- UTIL: ubah array gambar (BGR) menjadi data URI base64 ---
# Dengan cara ini gambar dikirim langsung ke browser TANPA disimpan ke disk.
def to_data_uri(image_bgr):
    success, buffer = cv2.imencode('.png', image_bgr)
    if not success:
        return None
    b64 = base64.b64encode(buffer).decode('utf-8')
    return f"data:image/png;base64,{b64}"


# ============================================================
#  PRA-PENGOLAHAN & EKSTRAKSI FITUR (replika notebook)
# ============================================================
def preprocess_image(image_rgb):
    """Resize -> Median filter -> Segmentasi Otsu -> konversi HSV."""
    img_resized = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_denoised = cv2.medianBlur(img_resized, MEDIAN_KERNEL)

    if USE_SEGMENTATION:
        gray = cv2.cvtColor(img_denoised, cv2.COLOR_RGB2GRAY)
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        img_segmented = cv2.bitwise_and(img_denoised, img_denoised, mask=mask)
    else:
        mask = np.ones((IMG_SIZE, IMG_SIZE), dtype=np.uint8) * 255
        img_segmented = img_denoised

    img_hsv = cv2.cvtColor(img_segmented, cv2.COLOR_RGB2HSV)
    return {
        'resized': img_resized, 'denoised': img_denoised,
        'mask': mask, 'segmented': img_segmented, 'hsv': img_hsv,
    }


def extract_hsv_features(image_hsv, mask=None):
    """6 fitur HSV: Mean & Std untuk H, S, V (hanya area daun hasil segmentasi)."""
    if mask is not None and (mask > 0).any():
        valid = mask > 0
        h, s, v = image_hsv[valid, 0], image_hsv[valid, 1], image_hsv[valid, 2]
    else:
        h = image_hsv[:, :, 0].ravel()
        s = image_hsv[:, :, 1].ravel()
        v = image_hsv[:, :, 2].ravel()
    return {
        'Mean_H': float(h.mean()), 'Mean_S': float(s.mean()), 'Mean_V': float(v.mean()),
        'Std_H': float(h.std()), 'Std_S': float(s.std()), 'Std_V': float(v.std()),
    }


def extract_glcm_features(image_rgb):
    """7 fitur GLCM pada sudut 0°: Contrast, Dissimilarity, Homogeneity,
    Energy, Correlation, ASM, Entropy (Entropy dihitung manual)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[GLCM_ANGLE_RAD],
                        levels=256, symmetric=True, normed=True)
    feats = {
        'Contrast':      float(graycoprops(glcm, 'contrast')[0, 0]),
        'Dissimilarity': float(graycoprops(glcm, 'dissimilarity')[0, 0]),
        'Homogeneity':   float(graycoprops(glcm, 'homogeneity')[0, 0]),
        'Energy':        float(graycoprops(glcm, 'energy')[0, 0]),
        'Correlation':   float(graycoprops(glcm, 'correlation')[0, 0]),
        'ASM':           float(graycoprops(glcm, 'ASM')[0, 0]),
    }
    p = glcm[:, :, 0, 0]
    p_pos = p[p > 0]
    feats['Entropy'] = float(-np.sum(p_pos * np.log2(p_pos)))
    return feats


# --- VALIDASI: cek apakah gambar mengandung cukup warna hijau (daun) ---
def is_valid_leaf(image_rgb):
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lower_green = np.array([30, 40, 40])
    upper_green = np.array([90, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    green_ratio = np.count_nonzero(mask) / (image_rgb.shape[0] * image_rgb.shape[1])
    print(f"DEBUG: Rasio Hijau = {green_ratio:.2f}")
    return green_ratio >= 0.15


# ============================================================
#  VISUALISASI UNTUK WEB
# ============================================================
def make_hsv_visual(image_rgb):
    """Konversi citra asli ke ruang warna HSV, tampilkan sebagai gambar."""
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    return to_data_uri(hsv)


def make_glcm_visual(image_rgb):
    """Visualisasikan matriks GLCM (sudut 0°) sebagai heatmap (skala log)."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[GLCM_ANGLE_RAD],
                        levels=256, symmetric=True, normed=True)
    matrix = glcm[:, :, 0, 0]
    matrix_log = np.log1p(matrix)
    norm = cv2.normalize(matrix_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    color = cv2.resize(color, (DISPLAY_SIZE, DISPLAY_SIZE), interpolation=cv2.INTER_NEAREST)
    return to_data_uri(color)


# ============================================================
#  ROUTE
# ============================================================
@app.route('/', methods=['GET', 'POST'])
def index():
    ctx = {
        'prediction': None, 'confidence': None,
        'image_url': None, 'hsv_url': None, 'glcm_url': None,
        'error': None, 'status_color': 'primary', 'message': None,
    }

    if request.method == 'POST':
        file = request.files.get('file')
        if file is None or file.filename == '':
            ctx['error'] = "Tidak ada file yang dipilih."
            return render_template('index.html', **ctx)

        try:
            # Baca gambar LANGSUNG dari memori — tidak pernah disimpan ke disk,
            # sehingga setelah dianalisis tidak ada file yang tertinggal.
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if img_bgr is None:
                ctx['error'] = "File yang diunggah bukan gambar yang valid."
                return render_template('index.html', **ctx)

            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # Versi tampilan untuk visualisasi web (citra asli, HSV, GLCM)
            img_display = cv2.resize(img_rgb, (DISPLAY_SIZE, DISPLAY_SIZE))
            ctx['image_url'] = to_data_uri(cv2.cvtColor(img_display, cv2.COLOR_RGB2BGR))
            ctx['hsv_url'] = make_hsv_visual(img_display)
            ctx['glcm_url'] = make_glcm_visual(img_display)

            # --- STEP 1: VALIDASI ---
            if not is_valid_leaf(img_display):
                ctx['prediction'] = "OBJEK TIDAK DIKENAL"
                ctx['error'] = "Gambar tidak terdeteksi sebagai daun sawi."
                ctx['status_color'] = "secondary"

            elif model is None or scaler is None:
                ctx['error'] = "Model belum dimuat di server. Periksa folder 'model/'."

            else:
                # --- STEP 2: PRA-PENGOLAHAN + EKSTRAKSI 13 FITUR ---
                pp = preprocess_image(img_rgb)
                hsv_feats = extract_hsv_features(pp['hsv'], mask=pp['mask'])
                glcm_feats = extract_glcm_features(pp['segmented'])
                feats_dict = {**hsv_feats, **glcm_feats}

                x = np.array([feats_dict[c] for c in ALL_FEATURES]).reshape(1, -1)
                x_scaled = scaler.transform(x)

                pred = int(model.predict(x_scaled)[0])
                proba = model.predict_proba(x_scaled)[0]
                ctx['confidence'] = round(float(proba[pred]) * 100, 2)

                if pred == 0:
                    ctx['prediction'] = "TANAMAN SEHAT"
                    ctx['status_color'] = "success"
                    ctx['message'] = "Tanaman terlihat sehat. Lanjutkan perawatan rutin."
                else:
                    ctx['prediction'] = "TERINDIKASI HAMA/PENYAKIT"
                    ctx['status_color'] = "danger"
                    ctx['message'] = "Segera lakukan isolasi dan penanganan hama."

        except Exception as e:
            ctx['error'] = f"Error processing: {e}"

    return render_template('index.html', **ctx)


if __name__ == '__main__':
    app.run(debug=True)
