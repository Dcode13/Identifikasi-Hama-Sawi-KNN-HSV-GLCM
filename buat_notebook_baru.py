# -*- coding: utf-8 -*-
"""
Membuat ulang knn_sawi_revised.ipynb sesuai Diagram Alur Rancangan Model:
  Pra-pengolahan -> Augmentasi -> Normalisasi & Pembagian ->
  Ekstraksi HSV (6) + GLCM (7 fitur sudut 0°) TERPISAH -> Gabungkan ->
  Cari K terbaik via Grid Search (K=1,3,5,7,9).

7 fitur GLCM: Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy.
Group-aware split dipakai untuk mencegah kebocoran data dari augmentasi.
"""
import json

CELLS = []
def md(s):   CELLS.append({"cell_type":"markdown","metadata":{},"source":s})
def code(s): CELLS.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s})

# ============== CELL 1 — Title ==============
md("""# IDENTIFIKASI HAMA SAWI — KNN HSV + GLCM (Gabungan)
## Ekstraksi Fitur HSV (6) + GLCM (7) → Kombinasi → KNN

**Penulis:** Fitra Ramadhan Hikaya (T3121060)
**Program Studi:** Teknik Informatika - Universitas Ichsan Gorontalo

---

### Alur Penelitian (sesuai Diagram Alur Rancangan Model):
1. **Pengumpulan Data** — Dataset Kaggle CAISIM (1000 citra PNG)
2. **Pra-Pengolahan** — Resize 512×512, Median Filter 3×3, Otsu Thresholding, Segmentasi
3. **Augmentasi Data** — Rotasi 0°, 90°, 180°, 270°
4. **Normalisasi & Pembagian Data** — Min-Max Scaling, Stratified Group-Split 80% latih : 20% uji
5. **Ekstraksi Fitur (terpisah, lalu digabungkan):**
   - **Fitur HSV** (6 fitur) → Mean & Std untuk Hue, Saturation, Value
   - **Fitur GLCM** (7 fitur) pada sudut **0°** → Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy
   - **Gabungan** → vektor 13 fitur per sampel
6. **Klasifikasi KNN** — Euclidean Distance + Grid Search (K = 1, 3, 5, 7, 9) + 5-Fold Group Cross-Validation
7. **Evaluasi** — Confusion Matrix, Akurasi, Precision, Recall, F1-Score""")

# ============== CELL 2 — 1. Import ==============
md("""## 1. Import Library yang Dibutuhkan""")

# ============== CELL 3 — imports ==============
code("""# Library standar
import os
import warnings
warnings.filterwarnings('ignore')

# Library pengolahan citra & komputasi numerik
import cv2
import numpy as np
import pandas as pd
from PIL import Image

# Library visualisasi
import matplotlib.pyplot as plt
import seaborn as sns

# Library ekstraksi fitur tekstur
from skimage.feature import graycomatrix, graycoprops

# Library machine learning
from sklearn.model_selection import (
    GridSearchCV, StratifiedGroupKFold, cross_val_score
)
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Utility
from tqdm import tqdm
import joblib
import random

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

print("✅ Semua library berhasil di-import.")
print(f"   OpenCV  : {cv2.__version__}")
print(f"   NumPy   : {np.__version__}")
print(f"   Pandas  : {pd.__version__}")""")

# ============== CELL 4 — 2. Konfigurasi ==============
md("""## 2. Konfigurasi Dataset & Parameter Eksperimen

- Dataset Kaggle CAISIM: 500 citra sawi sehat + 500 citra sawi berhama
- **Sudut GLCM**: 0° (sesuai diagram alur)
- **7 fitur GLCM**: Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy
- **Nilai K yang diuji**: 1, 3, 5, 7, 9""")

# ============== CELL 5 — config ==============
code("""# === Path Dataset ===
BASE_DIR  = r'D:\\project_sawi\\dataset'
DIR_SEHAT = os.path.join(BASE_DIR, 'sehat')
DIR_HAMA  = os.path.join(BASE_DIR, 'hama')

OUTPUT_DIR = r'D:\\project_sawi\\output'
MODEL_DIR  = r'D:\\project_sawi\\model'
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR,  exist_ok=True)

# === Parameter Pra-Pengolahan ===
IMG_SIZE         = 512
MEDIAN_KERNEL    = 3
USE_AUGMENTATION = True
USE_SEGMENTATION = True

# === Parameter Eksperimen ===
GLCM_ANGLE_RAD = 0.0          # sudut 0° sesuai diagram alur
K_VALUES       = [1, 3, 5, 7, 9]

# === Validasi Folder ===
if os.path.exists(DIR_SEHAT) and os.path.exists(DIR_HAMA):
    files_sehat = [f for f in os.listdir(DIR_SEHAT) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    files_hama  = [f for f in os.listdir(DIR_HAMA)  if f.lower().endswith(('.png','.jpg','.jpeg'))]
    print("✅ Folder dataset ditemukan!")
    print(f"   Lokasi          : {BASE_DIR}")
    print(f"   Sawi Sehat (0)  : {len(files_sehat)} citra")
    print(f"   Sawi Hama  (1)  : {len(files_hama)} citra")
    print(f"   TOTAL           : {len(files_sehat) + len(files_hama)} citra")
    print()
    print(f"   Resize          : {IMG_SIZE}×{IMG_SIZE} px")
    print(f"   Median kernel   : {MEDIAN_KERNEL}×{MEDIAN_KERNEL}")
    print(f"   Augmentasi      : {'ON (rotasi 0/90/180/270)' if USE_AUGMENTATION else 'OFF'}")
    print(f"   Segmentasi Otsu : {'ON' if USE_SEGMENTATION else 'OFF'}")
    print(f"   Sudut GLCM      : 0°")
    print(f"   Nilai K diuji   : {K_VALUES}")
else:
    print("❌ Folder dataset tidak ditemukan. Periksa BASE_DIR.")""")

# ============== CELL 6 — 3. Visualisasi sampel ==============
md("""## 3. Visualisasi Sampel Dataset (Sebelum Pra-Pengolahan)""")

# ============== CELL 7 — sample grid ==============
code("""def tampilkan_sampel_grid(folder_path, label, jumlah=4):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    samples = random.sample(files, min(jumlah, len(files)))
    fig, axes = plt.subplots(1, jumlah, figsize=(16, 4))
    fig.suptitle(f'Sampel Citra Kelas: {label}', fontsize=14, fontweight='bold')
    for ax, fname in zip(axes, samples):
        img = cv2.imread(os.path.join(folder_path, fname))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img); ax.set_title(fname, fontsize=9); ax.axis('off')
    plt.tight_layout(); plt.show()

print("🌱 Sampel Citra Sawi Sehat (Tanpa Hama):")
tampilkan_sampel_grid(DIR_SEHAT, 'Sehat (Label 0)')

print("\\n🐛 Sampel Citra Sawi Berhama:")
tampilkan_sampel_grid(DIR_HAMA, 'Hama (Label 1)')""")

# ============== CELL 8 — 4. Pra-pengolahan ==============
md("""## 4. Pipeline Pra-Pengolahan Data

Tahapan: **Resize → Median Filter → Otsu Thresholding → Morfologi → Segmentasi → Konversi HSV**""")

# ============== CELL 9 — preprocess function ==============
code("""def preprocess_image(image_rgb):
    '''
    Pipeline pra-pengolahan:
      1. Resize 512x512
      2. Reduksi noise dengan Median Filter
      3. Segmentasi background dengan Otsu Thresholding
      4. Morfologi closing + opening untuk membersihkan mask
      5. Konversi RGB -> HSV (untuk ekstraksi fitur warna)
    '''
    img_resized  = cv2.resize(image_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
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
        'original': image_rgb, 'resized': img_resized, 'denoised': img_denoised,
        'mask': mask, 'segmented': img_segmented, 'hsv': img_hsv,
    }

print("✅ Fungsi preprocess_image siap digunakan.")""")

# ============== CELL 10 — 4.1 visualisasi pra-pengolahan ==============
md("""### 4.1 Visualisasi Tahapan Pra-Pengolahan""")

# ============== CELL 11 — visualisasi preprocessing ==============
code("""def visualisasi_preprocessing(folder_path, label):
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png','.jpg','.jpeg'))]
    fname = random.choice(files)
    img = cv2.imread(os.path.join(folder_path, fname))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pp = preprocess_image(img)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    fig.suptitle(f'Tahapan Pra-Pengolahan - {label}', fontsize=14, fontweight='bold')
    panels = [('1. Citra Asli', pp['original']),
              (f'2. Resize {IMG_SIZE}×{IMG_SIZE}', pp['resized']),
              ('3. Median Filter', pp['denoised']),
              ('4. Otsu Mask', pp['mask']),
              ('5. Hasil Segmentasi', pp['segmented'])]
    for ax, (title, im) in zip(axes, panels):
        if 'Mask' in title: ax.imshow(im, cmap='gray')
        else: ax.imshow(im)
        ax.set_title(title); ax.axis('off')
    plt.tight_layout(); plt.show()

print("📊 Tahapan Pra-Pengolahan pada SAWI SEHAT:")
visualisasi_preprocessing(DIR_SEHAT, 'Sehat')

print("\\n📊 Tahapan Pra-Pengolahan pada SAWI BERHAMA:")
visualisasi_preprocessing(DIR_HAMA, 'Hama')""")

# ============== CELL 12 — 5. Augmentasi ==============
md("""## 5. Augmentasi Data — Rotasi 0°, 90°, 180°, 270°

Setiap citra diperbanyak 4× dengan rotasi 0°, 90°, 180°, dan 270° untuk meningkatkan keragaman data
sesuai rancangan pada BAB III. Dari 1000 citra asli menghasilkan 4000 sampel.""")

# ============== CELL 13 — augment_image function ==============
code("""def augment_image(image_rgb):
    '''Augmentasi rotasi 0°, 90°, 180°, 270°.'''
    return [
        (image_rgb,                                             '_0'),
        (cv2.rotate(image_rgb, cv2.ROTATE_90_CLOCKWISE),        '_90'),
        (cv2.rotate(image_rgb, cv2.ROTATE_180),                 '_180'),
        (cv2.rotate(image_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE), '_270'),
    ]

print("✅ Fungsi augment_image siap digunakan.")
print(f"   Total sampel hasil augmentasi: 1000 × 4 = 4000 sampel")""")

# ============== CELL 14 — 6. Ekstraksi Fitur ==============
md("""## 6. Ekstraksi Fitur HSV dan GLCM (TERPISAH)

Sesuai diagram alur, ekstraksi fitur dilakukan **secara terpisah** untuk HSV dan GLCM,
kemudian hasilnya **digabungkan** menjadi satu vektor fitur per sampel.

- **Fitur HSV (6 fitur)** → Mean & Std untuk channel Hue, Saturation, Value (menggunakan mask hasil segmentasi)
- **Fitur GLCM (7 fitur)** pada sudut 0° → Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy
- **Total vektor fitur** → 6 + 7 = **13 fitur per sampel**""")

# ============== CELL 15 — extraction functions ==============
code("""def extract_hsv_features(image_hsv, mask=None):
    '''
    Ekstraksi 6 fitur HSV: Mean dan Std untuk channel H, S, V.
    Hanya menghitung piksel di dalam area daun (mask) jika tersedia.
    '''
    if mask is not None and (mask > 0).any():
        valid = mask > 0
        h, s, v = image_hsv[valid, 0], image_hsv[valid, 1], image_hsv[valid, 2]
    else:
        h = image_hsv[:, :, 0].ravel()
        s = image_hsv[:, :, 1].ravel()
        v = image_hsv[:, :, 2].ravel()
    return {
        'Mean_H': float(h.mean()), 'Mean_S': float(s.mean()), 'Mean_V': float(v.mean()),
        'Std_H':  float(h.std()),  'Std_S':  float(s.std()),  'Std_V':  float(v.std()),
    }


def extract_glcm_features(image_rgb):
    '''
    Ekstraksi 7 fitur GLCM pada sudut 0°:
      1) Contrast  2) Dissimilarity  3) Homogeneity  4) Energy
      5) Correlation  6) ASM (Angular Second Moment)  7) Entropy (manual)
    '''
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(gray, distances=[1], angles=[GLCM_ANGLE_RAD],
                        levels=256, symmetric=True, normed=True)

    # 6 fitur dari skimage.graycoprops
    feats = {
        'Contrast':      float(graycoprops(glcm, 'contrast')[0, 0]),
        'Dissimilarity': float(graycoprops(glcm, 'dissimilarity')[0, 0]),
        'Homogeneity':   float(graycoprops(glcm, 'homogeneity')[0, 0]),
        'Energy':        float(graycoprops(glcm, 'energy')[0, 0]),
        'Correlation':   float(graycoprops(glcm, 'correlation')[0, 0]),
        'ASM':           float(graycoprops(glcm, 'ASM')[0, 0]),
    }

    # Entropy dihitung manual (tidak tersedia di graycoprops)
    p = glcm[:, :, 0, 0]
    p_pos = p[p > 0]
    feats['Entropy'] = float(-np.sum(p_pos * np.log2(p_pos)))
    return feats


print("✅ Fungsi ekstraksi siap digunakan.")
print(f"   HSV  : 6 fitur (Mean & Std H, S, V)")
print(f"   GLCM : 7 fitur (Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy)")
print(f"   Total: 13 fitur per sampel")""")

# ============== CELL 16 — 7. Proses Ekstraksi ==============
md("""## 7. Proses Ekstraksi Fitur pada Seluruh Dataset

Untuk setiap citra:
1. Augmentasi → 4 rotasi
2. Pra-pengolahan masing-masing rotasi
3. **Ekstraksi HSV secara terpisah** (6 fitur)
4. **Ekstraksi GLCM secara terpisah** (7 fitur sudut 0°)
5. **Gabungkan menjadi 1 vektor 13 fitur**

⏱️ *Proses ini memakan waktu sekitar 3–5 menit tergantung CPU.*""")

# ============== CELL 17 — extraction loop ==============
code("""records = []
categories = [(DIR_SEHAT, 0, 'Sehat'), (DIR_HAMA, 1, 'Hama')]

print("=" * 60)
print("MULAI EKSTRAKSI FITUR (HSV 6 + GLCM 7, gabungan = 13 fitur)")
print("=" * 60)

for folder_path, label, label_name in categories:
    files = sorted([f for f in os.listdir(folder_path)
                    if f.lower().endswith(('.png','.jpg','.jpeg'))])
    print(f"\\n📂 Memproses kelas: {label_name} ({len(files)} citra)")

    for fname in tqdm(files, desc=f'  Ekstraksi {label_name}'):
        img = cv2.imread(os.path.join(folder_path, fname))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        aug = augment_image(img) if USE_AUGMENTATION else [(img, '')]
        for aug_img, suffix in aug:
            pp = preprocess_image(aug_img)

            # === Ekstraksi HSV (terpisah) ===
            hsv_feats = extract_hsv_features(pp['hsv'], mask=pp['mask'])

            # === Ekstraksi GLCM (terpisah) ===
            glcm_feats = extract_glcm_features(pp['segmented'])

            # === GABUNGKAN keduanya ===
            rec = {'Source': fname + suffix, 'Label': label}
            rec.update(hsv_feats)
            rec.update(glcm_feats)
            records.append(rec)

df = pd.DataFrame(records)
print("\\n" + "=" * 60)
print(f"✅ EKSTRAKSI SELESAI: {len(df)} sampel, {len(df.columns)-2} fitur")
print("=" * 60)

# Simpan CSV
csv_path = os.path.join(OUTPUT_DIR, 'fitur_hsv_glcm_gabungan.csv')
df.to_csv(csv_path, index=False)
print(f"💾 Data fitur disimpan ke: {csv_path}")

print(f"\\n📊 Dimensi DataFrame: {df.shape}")
print(f"   Kelas Sehat (0): {(df['Label']==0).sum()} sampel")
print(f"   Kelas Hama  (1): {(df['Label']==1).sum()} sampel")

print("\\n📋 Contoh 3 baris pertama:")
df.head(3)""")

# ============== CELL 18 — 8. Statistik ==============
md("""## 8. Statistik Deskriptif per Kelas""")

# ============== CELL 19 — stats + boxplot ==============
code("""# === Daftar kolom fitur ===
HSV_FEATURES  = ['Mean_H','Mean_S','Mean_V','Std_H','Std_S','Std_V']
GLCM_FEATURES = ['Contrast','Dissimilarity','Homogeneity','Energy','Correlation','ASM','Entropy']
ALL_FEATURES  = HSV_FEATURES + GLCM_FEATURES   # 13 fitur

# === Statistik per kelas ===
print("📈 Rata-rata 6 Fitur HSV per Kelas:")
display(df.groupby('Label')[HSV_FEATURES].mean().round(4))

print("\\n📈 Rata-rata 7 Fitur GLCM (sudut 0°) per Kelas:")
display(df.groupby('Label')[GLCM_FEATURES].mean().round(4))

# === Boxplot semua fitur ===
fig, axes = plt.subplots(3, 5, figsize=(20, 11))
fig.suptitle('Distribusi 13 Fitur Gabungan HSV + GLCM per Kelas (0=Sehat, 1=Hama)',
             fontsize=14, fontweight='bold')
for ax, col in zip(axes.flatten(), ALL_FEATURES):
    df.boxplot(column=col, by='Label', ax=ax, grid=False)
    ax.set_title(col); ax.set_xlabel('Label')
# matikan subplot kosong (3x5=15, fitur=13)
for ax in axes.flatten()[len(ALL_FEATURES):]:
    ax.axis('off')
plt.suptitle('Distribusi 13 Fitur Gabungan HSV + GLCM per Kelas (0=Sehat, 1=Hama)',
             y=1.01, fontsize=14, fontweight='bold')
plt.tight_layout(); plt.show()""")

# ============== CELL 20 — 9. Split + Normalisasi ==============
md("""## 9. Pembagian Data (Group-aware) & Normalisasi Min-Max

> ⚠️ **PENTING — Pembagian berbasis GAMBAR (group-aware).**
> Karena augmentasi rotasi menghasilkan 4 salinan dari satu citra dengan fitur yang berkorelasi tinggi,
> pembagian dilakukan berbasis citra (group-aware) menggunakan `StratifiedGroupKFold` agar keempat
> rotasi satu citra dijamin berada pada sisi yang sama (data latih saja atau data uji saja).
> Hal ini mencegah **kebocoran data** yang dapat menyebabkan akurasi semu hingga 100%.

Setelah pembagian, dilakukan **Normalisasi Min-Max** ke rentang [0,1]. `MinMaxScaler` di-fit
**hanya pada data latih**, lalu di-transform ke data uji.""")

# ============== CELL 21 — split + scale ==============
code("""# === Group identifier: 4 rotasi satu citra berbagi 'group' yang sama ===
df['Group'] = (df['Source'].str.replace(r'_(0|90|180|270)$', '', regex=True)
               + '_kelas' + df['Label'].astype(str))

X = df[ALL_FEATURES].values
y = df['Label'].values
groups = df['Group'].values

# === Stratified Group-aware Split 80:20 ===
sgkf_split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
train_idx, test_idx = next(sgkf_split.split(X, y, groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]
groups_train    = groups[train_idx]

print(f"📊 Pembagian Data (Stratified + Group-aware):")
print(f"   Data Latih: {len(X_train)} sampel  ← dari {len(np.unique(groups_train))} gambar asli")
print(f"     - Sehat: {(y_train==0).sum()} | Hama: {(y_train==1).sum()}")
print(f"   Data Uji : {len(X_test)} sampel  ← dari {len(np.unique(groups[test_idx]))} gambar asli")
print(f"     - Sehat: {(y_test==0).sum()} | Hama: {(y_test==1).sum()}")

overlap = set(groups_train) & set(groups[test_idx])
status = '✅ AMAN (tidak ada kebocoran)' if len(overlap) == 0 else f'❌ BOCOR {len(overlap)} gambar'
print(f"   🔒 Gambar bocor train↔test: {len(overlap)}  → {status}")

# === Normalisasi Min-Max (fit pada train saja) ===
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print(f"\\n✅ Normalisasi Min-Max Scaling selesai (rentang [0, 1])")
print(f"\\n   Contoh data latih baris pertama (setelah normalisasi):")
print(f"   {np.round(X_train_scaled[0], 4)}")""")

# ============== CELL 22 — 10. Grid Search ==============
md("""## 10. Pencarian Nilai K Terbaik dengan Grid Search

Sesuai diagram alur, dilakukan pencarian K optimal melalui **Grid Search** yang dipadukan dengan
**5-Fold Stratified Group Cross-Validation**.

**Parameter yang dieksplorasi:**
- **Nilai K**: 1, 3, 5, 7, 9
- **Strategi pembobotan**: uniform & distance
- **Metrik jarak**: Euclidean""")

# ============== CELL 23 — grid search ==============
code("""# === Konfigurasi Grid Search ===
param_grid = {
    'n_neighbors': K_VALUES,
    'weights':     ['uniform', 'distance'],
    'metric':      ['euclidean'],
}

cv_strategy = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

print("🔍 Memulai Grid Search dengan 5-Fold Stratified Group Cross-Validation...")
print(f"   Total kombinasi parameter: {len(K_VALUES) * 2}")
print(f"   Total fitting           : {len(K_VALUES) * 2 * 5} model\\n")

grid_search = GridSearchCV(
    estimator=KNeighborsClassifier(),
    param_grid=param_grid,
    cv=cv_strategy,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
)
grid_search.fit(X_train_scaled, y_train, groups=groups_train)

print("\\n" + "=" * 60)
print("✅ GRID SEARCH SELESAI")
print("=" * 60)
print(f"🏆 Parameter Terbaik : {grid_search.best_params_}")
print(f"📈 Skor CV Terbaik  : {grid_search.best_score_*100:.2f}%")

best_k       = grid_search.best_params_['n_neighbors']
best_weights = grid_search.best_params_['weights']

print(f"\\n👉 Nilai K Optimal     : K = {best_k}")
print(f"👉 Strategi Pembobotan : {best_weights}")""")

# ============== CELL 24 — 10.1 Visualisasi Grid Search ==============
md("""### 10.1 Visualisasi Hasil Grid Search per Nilai K""")

# ============== CELL 25 — plot grid results ==============
code("""# === Ambil hasil cross-validation untuk setiap konfigurasi ===
cv_results = pd.DataFrame(grid_search.cv_results_)
pivot_acc = cv_results.pivot_table(index='param_n_neighbors', columns='param_weights',
                                   values='mean_test_score')
pivot_std = cv_results.pivot_table(index='param_n_neighbors', columns='param_weights',
                                   values='std_test_score')

# === Plot ===
fig, axes = plt.subplots(1, 2, figsize=(16, 5))

ax = axes[0]
for w in pivot_acc.columns:
    ax.errorbar(pivot_acc.index, pivot_acc[w]*100, yerr=pivot_std[w]*100,
                marker='o', lw=2, capsize=4, label=f'weights={w}')
ax.axvline(best_k, color='red', ls='--', alpha=0.5, label=f'K Optimal = {best_k}')
ax.set_xlabel('Nilai K'); ax.set_ylabel('Akurasi CV (%)')
ax.set_title('Akurasi 5-Fold Cross-Validation per Nilai K')
ax.set_xticks(pivot_acc.index); ax.grid(alpha=0.3); ax.legend()

ax = axes[1]; ax.axis('off')
summary = (pivot_acc.round(4) * 100)
summary.columns = [f'weights={c} (%)' for c in summary.columns]
table = ax.table(cellText=summary.values.round(2),
                 rowLabels=[f'K={k}' for k in summary.index],
                 colLabels=summary.columns,
                 cellLoc='center', loc='center')
table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1, 1.6)
ax.set_title('Tabel Akurasi CV (%) per Konfigurasi', pad=20)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'grid_search_results.png'), dpi=140, bbox_inches='tight')
plt.show()""")

# ============== CELL 26 — 11. Evaluasi Final ==============
md("""## 11. Evaluasi Model Final dengan K Terbaik

Metrik evaluasi (sesuai BAB III):
- **Akurasi** = (TP + TN) / (TP + TN + FP + FN)
- **Precision** = TP / (TP + FP)
- **Recall** = TP / (TP + FN)
- **F1-Score** = 2 × (Precision × Recall) / (Precision + Recall)""")

# ============== CELL 27 — evaluation ==============
code("""# === Model final ===
final_model = grid_search.best_estimator_
y_pred  = final_model.predict(X_test_scaled)
y_proba = final_model.predict_proba(X_test_scaled)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted')
rec  = recall_score(y_test, y_pred, average='weighted')
f1   = f1_score(y_test, y_pred, average='weighted')

print("=" * 60)
print(f"📊 HASIL EVALUASI MODEL FINAL (K = {best_k}, weights = {best_weights})")
print("=" * 60)
print(f"   Akurasi    : {acc*100:.2f}%")
print(f"   Precision  : {prec*100:.2f}%")
print(f"   Recall     : {rec*100:.2f}%")
print(f"   F1-Score   : {f1*100:.2f}%")
print("=" * 60)

print("\\n📋 Detail Classification Report:")
print(classification_report(y_test, y_pred,
                            target_names=['Sehat (0)','Hama (1)'], digits=4))""")

# ============== CELL 28 — 11.1 Confusion Matrix ==============
md("""### 11.1 Confusion Matrix""")

# ============== CELL 29 — confusion matrix ==============
code("""cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Prediksi Sehat','Prediksi Hama'],
            yticklabels=['Aktual Sehat','Aktual Hama'])
axes[0].set_title(f'Confusion Matrix (K={best_k}, weights={best_weights})')

pct = cm.astype(float) / cm.sum(axis=1)[:, None] * 100
sns.heatmap(pct, annot=True, fmt='.2f', cmap='Greens', ax=axes[1],
            xticklabels=['Prediksi Sehat','Prediksi Hama'],
            yticklabels=['Aktual Sehat','Aktual Hama'])
axes[1].set_title('Confusion Matrix Normalized (%)')

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'), dpi=140, bbox_inches='tight')
plt.show()

print(f"\\n🔍 Rincian Confusion Matrix:")
print(f"   True Negative  (TN) = {tn}  → citra sehat diprediksi sehat (benar)")
print(f"   True Positive  (TP) = {tp}  → citra hama diprediksi hama (benar)")
print(f"   False Positive (FP) = {fp}  → citra sehat salah diprediksi hama")
print(f"   False Negative (FN) = {fn}  ⚠️ → HAMA LOLOS diprediksi sehat")""")

# ============== CELL 30 — 12. Tabel perbandingan K ==============
md("""## 12. Tabel Perbandingan Performa untuk Semua Nilai K

Tabel ini menjadi rujukan utama untuk **BAB IV: Hasil Penelitian** pada laporan.""")

# ============== CELL 31 — per K table ==============
code("""results_list = []
for k in K_VALUES:
    knn = KNeighborsClassifier(n_neighbors=k, weights=best_weights, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    y_pred_k = knn.predict(X_test_scaled)
    cm_k = confusion_matrix(y_test, y_pred_k); tn_k, fp_k, fn_k, tp_k = cm_k.ravel()
    cv_scores = cross_val_score(knn, X_train_scaled, y_train, groups=groups_train,
                                cv=cv_strategy, scoring='accuracy')
    results_list.append({
        'Nilai K': k,
        'Akurasi Test (%)': round(accuracy_score(y_test, y_pred_k)*100, 2),
        'Precision (%)':    round(precision_score(y_test, y_pred_k, average='weighted')*100, 2),
        'Recall (%)':       round(recall_score(y_test, y_pred_k, average='weighted')*100, 2),
        'F1-Score (%)':     round(f1_score(y_test, y_pred_k, average='weighted')*100, 2),
        'CV Mean (%)':      round(cv_scores.mean()*100, 2),
        'CV Std (%)':       round(cv_scores.std()*100, 2),
        'TP': tp_k, 'TN': tn_k, 'FP': fp_k, 'FN': fn_k,
    })

df_compare = pd.DataFrame(results_list).set_index('Nilai K')
best_idx   = df_compare['Akurasi Test (%)'].idxmax()

print("=" * 90)
print(f"📊 TABEL PERBANDINGAN KINERJA KNN UNTUK SEMUA NILAI K (weights='{best_weights}')")
print("=" * 90)
display(df_compare.style.highlight_max(subset=['Akurasi Test (%)','F1-Score (%)'], color='lightgreen'))

print(f"\\n🏆 K terbaik berdasarkan akurasi test: K = {best_idx} ({df_compare.loc[best_idx, 'Akurasi Test (%)']}%)")

df_compare.to_csv(os.path.join(OUTPUT_DIR, 'perbandingan_kinerja_K.csv'))
print(f"💾 Tabel disimpan ke: perbandingan_kinerja_K.csv")""")

# ============== CELL 32 — 12.1 Visualisasi perbandingan ==============
code("""# === Visualisasi komprehensif perbandingan kinerja ===
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

# 1) Akurasi Test vs CV
ax = axes[0, 0]
ax.plot(df_compare.index, df_compare['Akurasi Test (%)'], marker='o', lw=2, label='Akurasi Test', color='steelblue')
ax.plot(df_compare.index, df_compare['CV Mean (%)'],     marker='s', lw=2, label='CV Mean',      color='darkorange')
ax.fill_between(df_compare.index,
                df_compare['CV Mean (%)'] - df_compare['CV Std (%)'],
                df_compare['CV Mean (%)'] + df_compare['CV Std (%)'],
                alpha=0.2, color='darkorange', label='CV ± 1 std')
ax.axvline(best_idx, color='red', ls='--', alpha=0.5, label=f'K Optimal = {best_idx}')
ax.set_xlabel('Nilai K'); ax.set_ylabel('Akurasi (%)'); ax.set_xticks(df_compare.index)
ax.set_title('Akurasi Test vs Cross-Validation per K'); ax.grid(alpha=0.3); ax.legend()

# 2) Precision, Recall, F1
ax = axes[0, 1]
ax.plot(df_compare.index, df_compare['Precision (%)'], marker='o', lw=2, label='Precision')
ax.plot(df_compare.index, df_compare['Recall (%)'],    marker='s', lw=2, label='Recall')
ax.plot(df_compare.index, df_compare['F1-Score (%)'],  marker='^', lw=2, label='F1-Score')
ax.set_xlabel('Nilai K'); ax.set_ylabel('Skor (%)'); ax.set_xticks(df_compare.index)
ax.set_title('Precision, Recall, F1-Score per K'); ax.grid(alpha=0.3); ax.legend()

# 3) FN vs FP
ax = axes[1, 0]
xp = np.arange(len(df_compare.index)); w = 0.35
ax.bar(xp - w/2, df_compare['FN'], w, label='Hama Lolos (FN) ⚠️', color='crimson')
ax.bar(xp + w/2, df_compare['FP'], w, label='Salah Tuduh (FP)',  color='goldenrod')
ax.set_xlabel('Nilai K'); ax.set_ylabel('Jumlah Sampel')
ax.set_xticks(xp); ax.set_xticklabels(df_compare.index)
ax.set_title('Analisis Kesalahan: FN vs FP per K'); ax.legend(); ax.grid(axis='y', alpha=0.3)

# 4) Stabilitas (CV Std)
ax = axes[1, 1]
ax.bar(df_compare.index.astype(str), df_compare['CV Std (%)'], color='mediumpurple')
ax.set_xlabel('Nilai K'); ax.set_ylabel('Standar Deviasi CV (%)')
ax.set_title('Stabilitas Model: Std CV per K\\n(semakin rendah = semakin stabil)')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'perbandingan_lengkap.png'), dpi=140, bbox_inches='tight')
plt.show()""")

# ============== CELL 33 — 13. Simpan model ==============
md("""## 13. Penyimpanan Model Final""")

# ============== CELL 34 — save model ==============
code("""model_path  = os.path.join(MODEL_DIR, f'knn_sawi_K{best_k}_{best_weights}.pkl')
scaler_path = os.path.join(MODEL_DIR, 'scaler_sawi.pkl')
config_path = os.path.join(MODEL_DIR, 'model_config.pkl')

model_config = {
    'best_k': best_k,
    'best_weights': best_weights,
    'metric': 'euclidean',
    'img_size': IMG_SIZE,
    'median_kernel': MEDIAN_KERNEL,
    'use_segmentation': USE_SEGMENTATION,
    'glcm_angle_deg': 0,
    'hsv_features': HSV_FEATURES,
    'glcm_features': GLCM_FEATURES,
    'all_features': ALL_FEATURES,
    'final_accuracy': float(acc),
    'final_precision': float(prec),
    'final_recall': float(rec),
    'final_f1': float(f1),
}

joblib.dump(final_model, model_path)
joblib.dump(scaler,      scaler_path)
joblib.dump(model_config, config_path)

print("=" * 60)
print("✅ MODEL FINAL BERHASIL DISIMPAN")
print("=" * 60)
print(f"📁 Model       : {model_path}")
print(f"📁 Scaler      : {scaler_path}")
print(f"📁 Konfigurasi : {config_path}")
print()
print(f"📊 Performa Final:")
print(f"   K = {best_k}, weights = '{best_weights}', metric = 'euclidean'")
print(f"   Akurasi  : {acc*100:.2f}%")
print(f"   Precision: {prec*100:.2f}%")
print(f"   Recall   : {rec*100:.2f}%")
print(f"   F1-Score : {f1*100:.2f}%")
print("=" * 60)""")

# ============== CELL 35 — 14. Uji Coba Prediksi ==============
md("""## 14. Uji Coba Prediksi Citra Baru

Fungsi `predict_image()` memakai pipeline pra-pengolahan **persis sama** dengan saat pelatihan,
lalu mengekstrak HSV (6) + GLCM (7) → gabungan 13 fitur → prediksi dengan model terbaik.""")

# ============== CELL 36 — predict_image ==============
code("""def predict_image(file_path, model=None, scaler=None, show=True):
    '''
    Prediksi citra sawi tunggal menggunakan model final.

    Parameters
    ----------
    file_path : str         path ke file citra (JPG/PNG/BMP)
    model    : KNN model   (default: final_model)
    scaler   : MinMaxScaler (default: scaler global)
    show     : bool         tampilkan visualisasi hasil
    '''
    if model  is None: model  = final_model
    if scaler is None: scaler = globals()['scaler']

    if not os.path.exists(file_path):
        print(f"❌ File tidak ditemukan: {file_path}")
        return None

    img = np.array(Image.open(file_path).convert('RGB'))
    pp  = preprocess_image(img)

    # Ekstraksi HSV + GLCM lalu gabungkan
    hsv_feats  = extract_hsv_features(pp['hsv'], mask=pp['mask'])
    glcm_feats = extract_glcm_features(pp['segmented'])
    feats_dict = {**hsv_feats, **glcm_feats}
    x = np.array([feats_dict[c] for c in ALL_FEATURES]).reshape(1, -1)
    x_scaled = scaler.transform(x)

    pred  = int(model.predict(x_scaled)[0])
    proba = model.predict_proba(x_scaled)[0]
    label = "SEHAT (Tanpa Hama) 🌱" if pred == 0 else "BERHAMA (Terinfeksi) 🐛"
    confidence = proba[pred] * 100

    if show:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(pp['original']); axes[0].set_title('Citra Input'); axes[0].axis('off')
        axes[1].imshow(pp['segmented']); axes[1].set_title('Setelah Pra-Pengolahan'); axes[1].axis('off')
        axes[2].bar(['Sehat','Hama'], proba*100, color=['green','crimson'])
        axes[2].set_ylim(0, 100); axes[2].set_ylabel('Probabilitas (%)')
        axes[2].set_title(f'Hasil: {label}\\nConfidence: {confidence:.2f}%')
        for i, v in enumerate(proba*100):
            axes[2].text(i, v+1, f'{v:.1f}%', ha='center', fontweight='bold')
        plt.tight_layout(); plt.show()

    return {
        'prediction': pred,
        'label': label,
        'confidence': float(confidence),
        'probabilities': {'Sehat': float(proba[0]), 'Hama': float(proba[1])},
        'features': feats_dict,
    }


print("✅ Fungsi predict_image() siap digunakan.")
print("📌 Contoh penggunaan:")
print("   hasil = predict_image('path/ke/citra/sawi.jpg')")
print("   print(hasil['label'], hasil['confidence'])")""")

# ============== CELL 37 — File picker ==============
code("""# === Uji Coba dengan File Picker GUI (opsional) ===
import tkinter as tk
from tkinter import filedialog

print("=== UJI COBA PREDIKSI CITRA LOKAL ===")
print("Membuka jendela pemilihan file...")

root = tk.Tk(); root.withdraw()
root.call('wm', 'attributes', '.', '-topmost', True)
file_path = filedialog.askopenfilename(
    title="Pilih Citra Sawi untuk Diprediksi",
    filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
root.destroy()

if file_path:
    hasil = predict_image(file_path)
    if hasil:
        print(f"\\n📊 Hasil Prediksi:")
        print(f"   Label      : {hasil['label']}")
        print(f"   Confidence : {hasil['confidence']:.2f}%")
        print(f"   Prob Sehat : {hasil['probabilities']['Sehat']*100:.2f}%")
        print(f"   Prob Hama  : {hasil['probabilities']['Hama']*100:.2f}%")
else:
    print("⚠️ Tidak ada file yang dipilih.")""")

# ============== CELL 38 — 15. Ringkasan ==============
md("""## 15. Ringkasan Penelitian

Notebook ini menerapkan **alur penelitian sesuai Diagram Alur Rancangan Model**:

| Tahapan | Status | Detail |
|---------|:------:|--------|
| Pengumpulan Data | ✅ | 1000 citra (500 sehat + 500 hama) |
| Pra-Pengolahan | ✅ | Resize 512×512, Median 3×3, Otsu Thresholding, Segmentasi |
| Augmentasi | ✅ | Rotasi 0°, 90°, 180°, 270° (total 4000 sampel) |
| Pembagian Data | ✅ | Stratified Group-Split 80:20 (anti-kebocoran data) |
| Normalisasi | ✅ | Min-Max Scaling ke rentang [0, 1] |
| **Ekstraksi Fitur HSV** | ✅ | 6 fitur warna (Mean & Std H, S, V) |
| **Ekstraksi Fitur GLCM** | ✅ | **7 fitur tekstur** pada sudut 0° (Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM, Entropy) |
| **Gabungan Fitur** | ✅ | 13 fitur per sampel |
| **Klasifikasi KNN** | ✅ | Grid Search K = 1, 3, 5, 7, 9, weights = uniform / distance |
| Evaluasi | ✅ | Confusion Matrix, Akurasi, Precision, Recall, F1-Score |
| Penyimpanan Model | ✅ | Model + scaler + config tersimpan |

### File yang Dihasilkan:
- `fitur_hsv_glcm_gabungan.csv` — vektor fitur lengkap per sampel
- `perbandingan_kinerja_K.csv` — tabel performa untuk semua nilai K
- `grid_search_results.png` — visualisasi hasil Grid Search
- `confusion_matrix.png` — Confusion Matrix model final
- `perbandingan_lengkap.png` — analisis lengkap per K
- `knn_sawi_K{K}_{weights}.pkl` — model KNN final
- `scaler_sawi.pkl` — Min-Max scaler
- `model_config.pkl` — konfigurasi model

### Catatan Metodologis:
- **Group-aware split** wajib karena augmentasi rotasi menghasilkan 4 salinan citra dengan
  fitur berkorelasi tinggi; tanpa pembagian berbasis citra, 4 rotasi satu citra dapat
  terpisah antara latih dan uji → menyebabkan **kebocoran data** dan akurasi semu.
- **Pemilihan K** didasarkan pada **CV Mean** (lebih representatif untuk generalisasi)
  bukan sekadar akurasi pada satu set uji tunggal.""")

# =================== ASSEMBLE & SAVE ===================
notebook = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name":"Python 3","language":"python","name":"python3"},
        "language_info": {"name":"python","version":"3.13.0","mimetype":"text/x-python",
                          "codemirror_mode":{"name":"ipython","version":3},
                          "pygments_lexer":"ipython3","nbconvert_exporter":"python",
                          "file_extension":".py"}
    },
    "nbformat": 4, "nbformat_minor": 5,
}

out = r'D:\project_sawi\knn_sawi_revised.ipynb'
with open(out, 'w', encoding='utf-8') as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"Notebook tersimpan: {out}")
print(f"Total cell: {len(CELLS)} ({sum(1 for c in CELLS if c['cell_type']=='markdown')} md + {sum(1 for c in CELLS if c['cell_type']=='code')} code)")
