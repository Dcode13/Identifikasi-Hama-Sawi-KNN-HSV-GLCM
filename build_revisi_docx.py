# -*- coding: utf-8 -*-
"""
Membangun dokumen revisi BAB IV, V, VI agar SESUAI dengan implementasi nyata
pada project_sawi (notebook knn_sawi_revised.ipynb + output/ + model/).

Sumber kebenaran:
  - output/perbandingan_kinerja_K.csv
  - output/fitur_hsv_glcm_gabungan.csv  (4000 sampel, 13 fitur)
  - model/model_config.pkl  (best_k=9, weights=distance, acc=0.895)
"""
import os
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

OUT_DIR = r'D:\project_sawi\output'
DOC_OUT = r'D:\project_sawi\BAB_IV_V_VI_Revisi.docx'

doc = Document()

# ---------- Style dasar ----------
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(12)
normal._element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')


def _set_cell_bg(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def bab(title):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(title)
    r.bold = True
    r.font.size = Pt(14)
    return p


def heading(num, text, size=12):
    p = doc.add_paragraph()
    r = p.add_run(f"{num} {text}")
    r.bold = True
    r.font.size = Pt(size)
    return p


def para(text, italic=False, justify=True):
    p = doc.add_paragraph()
    if justify:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Inches(0.4)
    r = p.add_run(text)
    r.italic = italic
    return p


def para_noindent(text, center=False):
    p = doc.add_paragraph()
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.add_run(text)
    return p


def listnum(items):
    for it in items:
        p = doc.add_paragraph(style='List Number')
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(it)


def caption(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11)
    return p


def add_table(headers, rows, col_bold_first=False):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = 'Table Grid'
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = ''
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(10)
        _set_cell_bg(hdr[i], 'BDD7EE')
    for row in rows:
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ''
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(10)
            if col_bold_first and i == 0:
                r.bold = True
    return t


def add_image(fname, width=6.2):
    path = os.path.join(OUT_DIR, fname)
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        para_noindent(f"[Gambar {fname} belum tersedia di folder output]", center=True)


def spacer():
    doc.add_paragraph()


# =========================================================================
# BAB IV
# =========================================================================
bab("BAB IV")
bab("HASIL PENELITIAN")
spacer()

# ---- 4.1 ----
heading("4.1", "Hasil Pengumpulan Data")
para("Pengumpulan data dilakukan dengan mengunduh dataset publik daun sawi (CAISIM) "
     "dari platform Kaggle, yang berisi citra tanaman sawi berformat PNG. Total citra "
     "yang berhasil dikumpulkan dan diekstraksi fiturnya berjumlah 1000 citra, terdiri "
     "dari 500 citra sawi sehat (kelas 0) dan 500 citra sawi yang terindikasi serangan "
     "hama (kelas 1). Distribusi jumlah data yang seimbang antar-kelas ini menjadi modal "
     "penting dalam menjaga objektivitas pelatihan model klasifikasi, sebab K-Nearest "
     "Neighbor sangat sensitif terhadap ketidakseimbangan kelas yang dapat memicu bias "
     "prediksi ke arah kelas mayoritas. Rincian distribusi data ditampilkan pada Tabel 4.1.")
caption("Tabel 4.1 Distribusi Data Hasil Pengumpulan")
add_table(["No", "Kelas", "Label", "Jumlah Citra"],
          [["1", "Sawi Sehat (tanpa hama)", "0", "500 citra"],
           ["2", "Sawi Berhama", "1", "500 citra"],
           ["Total", "-", "-", "1000 citra"]])
spacer()

# ---- 4.2 ----
heading("4.2", "Hasil Pra-Pengolahan Data")
para("Tahap pra-pengolahan data dilaksanakan sesuai prosedur yang telah dirancang pada "
     "BAB III, yang meliputi: resize citra ke dimensi 512×512 piksel, reduksi noise "
     "menggunakan Median Filter dengan kernel 3×3, segmentasi background menggunakan "
     "Otsu Thresholding, dan operasi morfologi closing–opening dengan kernel 5×5 untuk "
     "membersihkan mask hasil segmentasi. Citra hasil segmentasi kemudian dikonversi ke "
     "ruang warna HSV. Tahapan ini bertujuan menyiapkan citra agar memiliki kualitas dan "
     "format yang seragam, sehingga ekstraksi fitur HSV dan GLCM hanya berfokus pada area "
     "daun (Region of Interest) dan tidak terkontaminasi oleh latar belakang.")
para("Penerapan Otsu Thresholding terbukti efektif memisahkan area daun dari latar "
     "belakang secara otomatis, mengingat dataset memiliki variasi kondisi pencahayaan "
     "dan warna latar belakang yang beragam. Operasi morfologi closing–opening yang "
     "diterapkan setelah thresholding mampu menutup lubang-lubang kecil pada mask dan "
     "menghilangkan noise piksel terisolasi, sehingga area daun yang dihasilkan menjadi "
     "lebih utuh dan representatif untuk proses ekstraksi fitur.")
spacer()

# ---- 4.3 Augmentasi (BARU) ----
heading("4.3", "Hasil Augmentasi Data")
para("Untuk meningkatkan keragaman data latih dan ketahanan (robustness) model terhadap "
     "variasi orientasi citra di lapangan, dilakukan augmentasi data berupa rotasi pada "
     "empat sudut, yaitu 0°, 90°, 180°, dan 270°. Dengan demikian, setiap citra asli "
     "menghasilkan 4 varian sehingga total sampel meningkat dari 1000 citra menjadi 4000 "
     "sampel. Distribusi sampel hasil augmentasi ditampilkan pada Tabel 4.2.")
caption("Tabel 4.2 Distribusi Sampel Hasil Augmentasi")
add_table(["Kelas", "Citra Asli", "Rotasi", "Total Sampel"],
          [["Sehat (0)", "500", "× 4", "2000"],
           ["Hama (1)", "500", "× 4", "2000"],
           ["Total", "1000", "× 4", "4000"]])
para("Penting dicatat bahwa keempat rotasi yang berasal dari satu citra asli memiliki "
     "karakteristik fitur yang sangat berkorelasi. Oleh karena itu, pada tahap pembagian "
     "data (Subbab 4.5) digunakan strategi pembagian berbasis citra (group-aware) untuk "
     "mencegah kebocoran data (data leakage) antara data latih dan data uji.")
spacer()

# ---- 4.4 Ekstraksi Fitur ----
heading("4.4", "Hasil Ekstraksi Fitur HSV dan GLCM")
para("Setelah pra-pengolahan, dilakukan ekstraksi fitur warna HSV dan fitur tekstur GLCM "
     "secara terpisah, yang kemudian digabungkan menjadi satu vektor fitur per sampel. "
     "Fitur HSV menghasilkan 6 nilai per sampel, yaitu mean dan standard deviation untuk "
     "channel Hue, Saturation, dan Value, yang dihitung hanya pada area daun (mask hasil "
     "segmentasi). Fitur GLCM dihitung pada sudut 0° dan menghasilkan 7 nilai, yaitu "
     "Contrast, Dissimilarity, Homogeneity, Energy, Correlation, ASM (Angular Second "
     "Moment), dan Entropy. Dengan demikian, total vektor fitur per sampel berdimensi 13 "
     "(6 fitur HSV + 7 fitur GLCM).")
para("Tabel 4.3 menampilkan rata-rata nilai setiap fitur per kelas (dihitung dari 4000 "
     "sampel hasil augmentasi) yang menunjukkan karakteristik pembeda antara citra sawi "
     "sehat dan sawi berhama.")
caption("Tabel 4.3 Rata-rata Nilai Fitur per Kelas")
add_table(["Fitur", "Sehat (Label 0)", "Hama (Label 1)"],
          [["Mean_H", "56.7106", "49.9478"],
           ["Mean_S", "113.8376", "146.1785"],
           ["Mean_V", "102.1160", "120.4413"],
           ["Std_H", "11.2830", "9.8354"],
           ["Std_S", "28.2656", "33.1748"],
           ["Std_V", "26.0406", "25.3953"],
           ["Contrast", "145.9960", "233.6335"],
           ["Dissimilarity", "1.9066", "2.6766"],
           ["Homogeneity", "0.8199", "0.7682"],
           ["Energy", "0.6382", "0.5476"],
           ["Correlation", "0.9610", "0.9536"],
           ["ASM", "0.4280", "0.3352"],
           ["Entropy", "4.3056", "5.2048"]],
          col_bold_first=True)
para("Berdasarkan Tabel 4.3, terdapat perbedaan karakteristik yang konsisten antara kedua "
     "kelas. Pada fitur warna, nilai Mean_S (saturasi) kelas hama (146.18) jauh lebih "
     "tinggi dibandingkan kelas sehat (113.84), yang mengindikasikan perubahan saturasi "
     "warna pada daun terinfeksi akibat munculnya bercak-bercak gejala serangan. Pada "
     "fitur tekstur, nilai Contrast kelas hama (233.63) jauh lebih tinggi dari kelas "
     "sehat (146.00), demikian pula Dissimilarity (2.68 vs 1.91) dan Entropy (5.20 vs "
     "4.31). Sebaliknya, nilai Homogeneity, Energy, dan ASM kelas hama lebih rendah. Pola "
     "ini menunjukkan bahwa permukaan daun berhama memiliki tekstur yang lebih kasar dan "
     "tidak teratur (entropi tinggi, homogenitas rendah) akibat kerusakan jaringan daun, "
     "sehingga fitur tekstur GLCM memberikan daya pisah yang kuat antar-kelas.")
para("Visualisasi distribusi setiap fitur per kelas dalam bentuk boxplot ditampilkan pada "
     "Gambar 4.1.")
add_image("boxplot_fitur.png", width=6.4)
caption("Gambar 4.1 Distribusi 13 Fitur HSV + GLCM per Kelas")
spacer()

# ---- 4.5 Pembagian + Normalisasi ----
heading("4.5", "Hasil Pembagian Data (Group-aware) dan Normalisasi")
para("Dataset hasil ekstraksi fitur sebanyak 4000 sampel dibagi menjadi dua subset "
     "dengan proporsi sekitar 80% data latih dan 20% data uji menggunakan strategi "
     "Stratified Group Split (StratifiedGroupKFold). Berbeda dengan stratified split "
     "biasa, strategi group-aware ini menjamin bahwa keempat rotasi dari satu citra asli "
     "selalu berada pada sisi yang sama — seluruhnya di data latih atau seluruhnya di "
     "data uji. Hal ini wajib dilakukan karena tanpa pembagian berbasis citra, rotasi "
     "dari citra yang sama dapat bocor ke kedua subset dan menyebabkan akurasi semu "
     "(hingga mendekati 100%) yang tidak merepresentasikan kemampuan generalisasi model "
     "yang sebenarnya. Hasil pembagian data ditampilkan pada Tabel 4.4.")
caption("Tabel 4.4 Hasil Pembagian Data Latih dan Data Uji")
add_table(["Subset Data", "Sehat (0)", "Hama (1)", "Total Sampel", "Gambar Asli"],
          [["Data Latih (±80%)", "1588", "1612", "3200", "800"],
           ["Data Uji (±20%)", "412", "388", "800", "200"],
           ["Total", "2000", "2000", "4000", "1000"]],
          col_bold_first=True)
para("Verifikasi terhadap pembagian menunjukkan tidak ada satu pun gambar asli yang "
     "tumpang tindih (overlap = 0) antara data latih dan data uji, sehingga pembagian "
     "dinyatakan aman dari kebocoran data. Data uji terdiri dari 800 sampel (412 Sehat "
     "dan 388 Hama) yang berasal dari 200 gambar asli yang sama sekali tidak pernah "
     "dilihat model selama pelatihan.")
para("Setelah pembagian data, dilakukan normalisasi menggunakan Min-Max Scaling yang "
     "mentransformasikan nilai setiap fitur ke rentang [0, 1]. Scaler di-fit hanya pada "
     "data latih, lalu di-transform ke data uji untuk mencegah kebocoran informasi "
     "statistik data uji. Normalisasi ini penting bagi algoritma KNN karena perhitungan "
     "jarak Euclidean sangat dipengaruhi oleh skala numerik fitur; tanpa normalisasi, "
     "fitur dengan rentang nilai besar (seperti Contrast yang dapat mencapai ratusan) "
     "akan mendominasi perhitungan jarak dibanding fitur dengan rentang kecil (seperti "
     "Energy atau Correlation yang berkisar 0–1).")
spacer()

# ---- 4.6 Variasi K ----
heading("4.6", "Hasil Pengujian Variasi Nilai K")
para("Pengujian dilakukan secara sistematis terhadap lima variasi nilai K (1, 3, 5, 7, "
     "dan 9) menggunakan metode Grid Search yang dipadukan dengan 5-Fold Stratified Group "
     "Cross-Validation pada data latih. Selain nilai K, Grid Search juga mengeksplorasi "
     "strategi pembobotan (uniform dan distance) dengan metrik jarak Euclidean. "
     "Pendekatan ini bertujuan mendapatkan konfigurasi yang optimal secara empiris, bukan "
     "sekadar pilihan default. Hasil Grid Search merekomendasikan konfigurasi terbaik "
     "yaitu K=9 dengan strategi pembobotan distance.")
para("Tabel 4.5 menampilkan hasil pengujian lengkap untuk seluruh nilai K (dengan "
     "pembobotan distance), mencakup akurasi pada data uji, precision, recall, F1-score, "
     "serta rata-rata akurasi dan standar deviasi dari 5-Fold Group Cross-Validation.")
caption("Tabel 4.5 Hasil Pengujian KNN untuk Berbagai Nilai K (weights = distance)")
add_table(["K", "Akurasi Test (%)", "Precision (%)", "Recall (%)", "F1 (%)", "CV Mean (%)", "CV Std (%)"],
          [["1", "88.50", "88.71", "88.50", "88.50", "82.88", "4.44"],
           ["3", "88.50", "88.71", "88.50", "88.50", "82.88", "4.44"],
           ["5", "88.00", "88.11", "88.00", "88.00", "82.81", "2.94"],
           ["7", "88.00", "88.11", "88.00", "88.00", "82.81", "2.94"],
           ["9", "89.50", "89.54", "89.50", "89.50", "83.75", "3.82"]],
          col_bold_first=True)
para("Berdasarkan Tabel 4.5, K=9 memberikan performa terbaik secara konsisten dari kedua "
     "sudut pandang: akurasi data uji tertinggi (89.50%) sekaligus rata-rata akurasi "
     "5-Fold Cross-Validation tertinggi (83.75%). Karena unggul baik pada data uji maupun "
     "pada estimasi generalisasi (Cross-Validation), K=9 dipilih sebagai konfigurasi "
     "optimal. Perlu dicatat pula pola menarik bahwa pasangan K=1 dengan K=3, serta K=5 "
     "dengan K=7, menghasilkan metrik yang identik. Hal ini merupakan konsekuensi dari "
     "pembobotan distance: tetangga yang lebih jauh memberikan kontribusi bobot yang "
     "sangat kecil, sehingga penambahan tetangga dalam rentang tersebut tidak mengubah "
     "hasil voting berbobot. Adapun standar deviasi CV terendah dimiliki K=5 dan K=7 "
     "(2.94%), sedangkan K=1 dan K=3 memiliki standar deviasi tertinggi (4.44%) yang "
     "menandakan kepekaan terhadap noise pada K kecil.")
para("Adanya selisih (gap) antara akurasi data uji (89.50%) dan rata-rata Cross-Validation "
     "(83.75%) merupakan hal yang wajar pada skema group-aware. Cross-Validation berbasis "
     "grup menahan seluruh rotasi sebuah citra pada satu fold, sehingga menghasilkan "
     "estimasi yang lebih ketat dan konservatif. Kedua angka tersebut sama-sama "
     "mengonfirmasi bahwa model belajar pola yang sebenarnya — bukan menghafal — karena "
     "tidak terjadi kebocoran data.")
para("Tren akurasi model terhadap variasi nilai K serta perbandingan keempat metrik "
     "evaluasi divisualisasikan pada Gambar 4.2 (hasil Grid Search) dan Gambar 4.3 "
     "(analisis perbandingan lengkap per nilai K).")
add_image("grid_search_results.png", width=6.4)
caption("Gambar 4.2 Hasil Grid Search: Akurasi 5-Fold Cross-Validation per Nilai K")
add_image("perbandingan_lengkap.png", width=6.4)
caption("Gambar 4.3 Perbandingan Lengkap Kinerja per Nilai K "
        "(Akurasi Test vs CV, Precision/Recall/F1, FN vs FP, dan Stabilitas CV)")
spacer()

# ---- 4.7 Confusion Matrix ----
heading("4.7", "Analisis Confusion Matrix")
para("Evaluasi mendalam dilakukan menggunakan Confusion Matrix untuk memahami pola "
     "kesalahan klasifikasi pada setiap kelas. Gambar 4.4 menampilkan Confusion Matrix "
     "untuk model terbaik (K=9, distance) dalam bentuk jumlah sampel dan persentase, "
     "dievaluasi pada 800 sampel data uji.")
add_image("confusion_matrix.png", width=6.2)
caption("Gambar 4.4 Confusion Matrix Model Terbaik (K=9, weights = distance)")
para("Berdasarkan Confusion Matrix pada Gambar 4.4, model K=9 menghasilkan rincian "
     "prediksi sebagai berikut (dengan kelas positif = Hama):")
listnum([
    "True Negative (TN) = 364: model dengan benar memprediksi 364 dari 412 sampel sehat "
    "sebagai sehat (88.35% pada kelas sehat).",
    "True Positive (TP) = 352: model dengan benar memprediksi 352 dari 388 sampel berhama "
    "sebagai hama (90.72% pada kelas hama).",
    "False Positive (FP) = 48: 48 sampel sehat keliru diprediksi sebagai berhama. "
    "Kesalahan ini relatif tidak berbahaya karena hanya menyebabkan petani melakukan "
    "pemeriksaan ulang.",
    "False Negative (FN) = 36: 36 sampel berhama lolos terdeteksi sebagai sehat. Kesalahan "
    "ini lebih kritis karena dapat menyebabkan keterlambatan penanganan hama di lapangan.",
])
para("Dari analisis FN vs FP pada Gambar 4.3 (panel kiri-bawah), terlihat bahwa pada "
     "model terbaik K=9 jumlah FN (36) lebih rendah dibanding FP (48). Artinya, model "
     "cenderung lebih sensitif dalam menandai kemungkinan hama — recall kelas hama "
     "mencapai 90.72% sehingga hanya sekitar 9.28% citra berhama yang lolos deteksi. "
     "Untuk konteks pertanian, karakteristik ini menguntungkan karena meminimalkan risiko "
     "hama lolos yang berdampak ekonomis lebih besar dibanding salah tuduh.")
spacer()

# ---- 4.8 Classification report ----
heading("4.8", "Laporan Klasifikasi Model Terbaik")
para("Tabel 4.6 menyajikan laporan klasifikasi (classification report) lengkap untuk "
     "model dengan K=9 dan pembobotan distance yang merupakan konfigurasi optimal hasil "
     "Grid Search.")
caption("Tabel 4.6 Classification Report Model Terbaik (K=9, distance)")
add_table(["Kelas", "Precision", "Recall", "F1-Score", "Support"],
          [["Sehat (0)", "0.9100", "0.8835", "0.8966", "412"],
           ["Hama (1)", "0.8800", "0.9072", "0.8934", "388"],
           ["Accuracy", "-", "-", "0.8950", "800"],
           ["Macro Avg", "0.8950", "0.8954", "0.8950", "800"],
           ["Weighted Avg", "0.8954", "0.8950", "0.8950", "800"]],
          col_bold_first=True)
para("Berdasarkan Tabel 4.6, kelas Sehat memiliki Precision tinggi (0.9100) dengan Recall "
     "0.8835, sedangkan kelas Hama memiliki Recall tinggi (0.9072) dengan Precision "
     "0.8800. Artinya, model sangat baik dalam menjaring citra berhama (sedikit yang "
     "lolos), dengan kompensasi berupa sebagian kecil citra sehat yang ikut tertandai "
     "sebagai hama. Akurasi keseluruhan mencapai 89.50% dengan nilai macro dan weighted "
     "average yang seimbang (sekitar 0.8950), menandakan performa yang merata pada kedua "
     "kelas — konsisten dengan dataset yang seimbang.")
spacer()

# ---- 4.9 Perhitungan manual ----
heading("4.9", "Perhitungan Manual Algoritma KNN")
para("Untuk memberikan gambaran cara kerja algoritma secara rinci, berikut diuraikan "
     "perhitungan manual KNN (K=9, pembobotan distance) pada salah satu sampel data uji, "
     "yaitu citra 100.png (rotasi 0°) yang berlabel sebenarnya Hama (1).")

heading("4.9.1", "Normalisasi Min-Max", size=11)
para("Setiap fitur dinormalisasi ke rentang [0,1] menggunakan persamaan berikut, dengan "
     "nilai minimum dan maksimum diambil hanya dari data latih:")
para_noindent("x' = ( x − x_min ) / ( x_max − x_min )")
caption("Tabel 4.7 Normalisasi 13 Fitur Sampel Uji 100.png")
add_table(["Fitur", "Nilai Asli (x)", "x_min", "x_max", "Hasil (x')"],
          [["Mean_H", "59.9395", "21.2751", "135.2211", "0.3393"],
           ["Mean_S", "107.0045", "40.2970", "250.7675", "0.3169"],
           ["Mean_V", "89.6726", "28.4833", "184.9133", "0.3912"],
           ["Std_H", "12.2332", "1.0588", "67.1560", "0.1691"],
           ["Std_S", "27.0129", "8.1050", "63.3874", "0.3420"],
           ["Std_V", "30.8138", "6.7840", "44.9271", "0.6300"],
           ["Contrast", "80.2276", "4.0589", "970.7714", "0.0788"],
           ["Dissimilarity", "1.0326", "0.0721", "6.8039", "0.1427"],
           ["Homogeneity", "0.9173", "0.4648", "0.9911", "0.8598"],
           ["Energy", "0.8421", "0.0708", "0.9740", "0.8540"],
           ["Correlation", "0.9539", "0.8669", "0.9923", "0.6941"],
           ["ASM", "0.7092", "0.0050", "0.9487", "0.7462"],
           ["Entropy", "2.2234", "0.3582", "9.1650", "0.2118"]],
          col_bold_first=True)
para("Contoh perhitungan pada fitur Mean_H: x' = (59.9395 − 21.2751) / (135.2211 − "
     "21.2751) = 38.6644 / 113.9460 = 0.3393.")

heading("4.9.2", "Menghitung Jarak Euclidean", size=11)
para("Jarak antara sampel uji x dan setiap data latih x_i dihitung dengan persamaan jarak "
     "Euclidean pada 13 dimensi fitur:")
para_noindent("d( x , x_i ) = √ ( Σ ( x_j − x_ij )² )")
para("Sebagai contoh, perhitungan jarak terhadap tetangga terdekat (citra 257.png rotasi "
     "180°) diuraikan pada Tabel 4.8.")
caption("Tabel 4.8 Perhitungan Jarak Euclidean ke Tetangga Terdekat (257.png_180)")
add_table(["Fitur", "Uji (x_j)", "Latih (x_ij)", "(x_j − x_ij)²"],
          [["Mean_H", "0.3393", "0.3535", "0.000201"],
           ["Mean_S", "0.3169", "0.3494", "0.001055"],
           ["Mean_V", "0.3912", "0.3429", "0.002329"],
           ["Std_H", "0.1691", "0.1834", "0.000204"],
           ["Std_S", "0.3420", "0.3885", "0.002158"],
           ["Std_V", "0.6300", "0.6624", "0.001050"],
           ["Contrast", "0.0788", "0.0797", "0.000001"],
           ["Dissimilarity", "0.1427", "0.1515", "0.000077"],
           ["Homogeneity", "0.8598", "0.8676", "0.000060"],
           ["Energy", "0.8540", "0.8120", "0.001760"],
           ["Correlation", "0.6941", "0.7105", "0.000268"],
           ["ASM", "0.7462", "0.6801", "0.004370"],
           ["Entropy", "0.2118", "0.2372", "0.000645"],
           ["JUMLAH", "", "", "0.014178"]],
          col_bold_first=True)
para_noindent("d = √0.014178 = 0.1191")

heading("4.9.3", "Mengurutkan dan Mengambil K = 9 Tetangga Terdekat", size=11)
para("Seluruh jarak diurutkan dari yang terkecil, lalu diambil 9 tetangga terdekat "
     "seperti ditampilkan pada Tabel 4.9. Tampak bahwa tetangga terdekat berasal dari "
     "citra latih yang berbeda (257.png, 451.png, 99.png) — masing-masing muncul dalam "
     "beberapa varian rotasi sebagai konsekuensi augmentasi, dan dijamin tidak ada yang "
     "berasal dari citra uji itu sendiri (pembagian group-aware).")
caption("Tabel 4.9 Sembilan Tetangga Terdekat Sampel Uji 100.png")
add_table(["Rank", "Tetangga", "Jarak (d)", "Label", "Bobot (1/d)"],
          [["1", "257.png_180", "0.1191", "Hama (1)", "8.3982"],
           ["2", "257.png_0", "0.1191", "Hama (1)", "8.3982"],
           ["3", "257.png_90", "0.1286", "Hama (1)", "7.7763"],
           ["4", "257.png_270", "0.1286", "Hama (1)", "7.7763"],
           ["5", "451.png_90", "0.1526", "Sehat (0)", "6.5544"],
           ["6", "451.png_270", "0.1526", "Sehat (0)", "6.5544"],
           ["7", "99.png_270", "0.1534", "Hama (1)", "6.5191"],
           ["8", "99.png_90", "0.1534", "Hama (1)", "6.5191"],
           ["9", "99.png_180", "0.1553", "Hama (1)", "6.4391"]])

heading("4.9.4", "Pembobotan Jarak dan Voting", size=11)
para("Karena strategi pembobotan yang digunakan adalah distance, setiap tetangga diberi "
     "bobot w = 1/d, kemudian bobot dijumlahkan menurut kelasnya (7 tetangga Hama dan 2 "
     "tetangga Sehat):")
para_noindent("W_Hama  = 8.3982 + 8.3982 + 7.7763 + 7.7763 + 6.5191 + 6.5191 + 6.4391 = 51.8263")
para_noindent("W_Sehat = 6.5544 + 6.5544 = 13.1088")
para("Probabilitas tiap kelas dihitung dari proporsi bobotnya:")
para_noindent("P(Hama)  = 51.8263 / (51.8263 + 13.1088) = 0.7981  (79.81%)")
para_noindent("P(Sehat) = 13.1088 / 64.9351 = 0.2019  (20.19%)")
para("Karena W_Hama > W_Sehat, maka sampel uji 100.png diklasifikasikan sebagai HAMA (1), "
     "dan hasil ini sesuai dengan label sebenarnya sehingga klasifikasi dinyatakan benar.")
spacer()

# ---- 4.10 Perhitungan Confusion Matrix (metrik) ----
heading("4.10", "Perhitungan Metrik Evaluasi dari Confusion Matrix")
para("Evaluasi dilakukan pada 800 sampel data uji (412 citra Sehat dan 388 citra Hama). "
     "Hasil klasifikasi model terbaik (K=9) dirangkum dalam confusion matrix pada Tabel "
     "4.10.")
caption("Tabel 4.10 Confusion Matrix Model K=9 (kelas positif = Hama)")
add_table(["", "Prediksi: Sehat", "Prediksi: Hama"],
          [["Aktual: Sehat", "TN = 364", "FP = 48"],
           ["Aktual: Hama", "FN = 36", "TP = 352"]],
          col_bold_first=True)
para("Keterangan: TP = 352 (citra Hama diprediksi Hama, benar); TN = 364 (citra Sehat "
     "diprediksi Sehat, benar); FP = 48 (citra Sehat keliru diprediksi Hama); FN = 36 "
     "(citra Hama lolos, keliru diprediksi Sehat).")
para_noindent("Akurasi = (TP + TN) / (TP + TN + FP + FN) = (352 + 364) / 800 = 716 / 800 = 0.8950 (89.50%)")
para("Precision, Recall, dan F1-Score per kelas:")
para_noindent("Kelas Hama (positif):")
para_noindent("   Precision = TP / (TP + FP) = 352 / 400 = 0.8800 (88.00%)")
para_noindent("   Recall    = TP / (TP + FN) = 352 / 388 = 0.9072 (90.72%)")
para_noindent("   F1        = 2 × (P × R) / (P + R) = 0.8934 (89.34%)")
para_noindent("Kelas Sehat:")
para_noindent("   Precision = TN / (TN + FN) = 364 / 400 = 0.9100 (91.00%)")
para_noindent("   Recall    = TN / (TN + FP) = 364 / 412 = 0.8835 (88.35%)")
para_noindent("   F1        = 0.8966 (89.66%)")
para("Rata-rata tertimbang (weighted average) dihitung berdasarkan jumlah sampel tiap "
     "kelas (Sehat = 412, Hama = 388):")
para_noindent("Precision_w = (412 × 0.9100 + 388 × 0.8800) / 800 = 0.8954 (89.54%)")
para_noindent("Recall_w    = (412 × 0.8835 + 388 × 0.9072) / 800 = 0.8950 (89.50%)")
para_noindent("F1_w        = (412 × 0.8966 + 388 × 0.8934) / 800 = 0.8950 (89.50%)")
para("Nilai akurasi sebesar 89.50% merupakan angka yang realistis (bukan 100%) dan "
     "diperoleh dari skema pembagian group-aware yang bebas kebocoran data. Hal ini "
     "menunjukkan bahwa model benar-benar mempelajari pola pembeda antara citra sawi "
     "sehat dan berhama, bukan sekadar menghafal data latih.")

doc.add_page_break()

# =========================================================================
# BAB V
# =========================================================================
bab("BAB V")
bab("PEMBAHASAN")
spacer()

heading("5.1", "Performa Model Identifikasi Hama Sawi")
para("Model identifikasi hama sawi yang dibangun menggunakan kombinasi ekstraksi fitur "
     "HSV (6 fitur) dan GLCM (7 fitur, sudut 0°) — total 13 fitur — dengan algoritma "
     "K-Nearest Neighbor pada konfigurasi K=9 dan pembobotan distance berhasil mencapai "
     "akurasi 89.50% pada data uji dan 83.75% pada 5-Fold Group Cross-Validation. Hasil "
     "ini menjawab rumusan masalah pertama mengenai performa kombinasi fitur HSV+GLCM "
     "dengan KNN untuk identifikasi hama sawi. Akurasi yang dicapai berada pada level "
     "yang kompetitif jika dibandingkan dengan penelitian terdahulu pada domain serupa, "
     "sebagaimana ditunjukkan pada Tabel 5.1.")
caption("Tabel 5.1 Perbandingan Hasil Penelitian dengan Penelitian Terdahulu")
add_table(["Peneliti", "Objek", "Metode", "Akurasi"],
          [["Yuliani dkk. (2019)", "Hama Daun Kelapa Sawit", "KNN + Zoning", "55–72.5%"],
           ["Rustanto dkk. (2024)", "Penyakit Daun Padi", "GLCM + KNN", "73%"],
           ["Sari & Sari (2022)", "Bunga Mawar", "HSV + GLCM + KNN", "96%"],
           ["Penelitian Ini", "Hama Daun Sawi", "HSV + GLCM + KNN", "89.50%"]],
          col_bold_first=True)
para("Hasil penelitian ini melampaui akurasi penelitian Yuliani dkk. (2019) pada hama "
     "kelapa sawit dan Rustanto dkk. (2024) pada penyakit padi yang hanya menggunakan "
     "satu jenis fitur. Hal ini membuktikan bahwa kombinasi fitur warna (HSV) dan tekstur "
     "(GLCM) secara komplementer mampu memberikan representasi citra yang lebih kaya untuk "
     "algoritma KNN. Penambahan tiga fitur tekstur (Dissimilarity, ASM, dan Entropy) pada "
     "GLCM turut memperkuat daya pisah antar-kelas, terutama karena daun berhama memiliki "
     "entropi dan kontras yang jauh lebih tinggi. Meskipun demikian, akurasi belum "
     "mencapai level penelitian Sari & Sari (2022) pada bunga mawar (96%), yang dapat "
     "dijelaskan oleh perbedaan karakteristik objek: variasi visual antar jenis bunga "
     "mawar lebih jelas dibanding gradasi gejala hama pada daun sawi yang kadang sangat "
     "halus pada tahap awal serangan.")
para("Perlu ditekankan bahwa angka akurasi pada penelitian ini diperoleh melalui skema "
     "pembagian data group-aware yang mencegah kebocoran data dari augmentasi. Dengan "
     "demikian, nilai 89.50% bersifat jujur dan dapat dipercaya sebagai estimasi "
     "kemampuan generalisasi model pada citra yang benar-benar baru, bukan akurasi semu "
     "akibat data uji yang berkorelasi dengan data latih.")
spacer()

heading("5.2", "Pengaruh Variasi Nilai K")
para("Hasil pengujian menjawab rumusan masalah kedua mengenai pengaruh variasi nilai K. "
     "Pada rentang yang diuji (K = 1 sampai 9), akurasi data uji relatif stabil pada "
     "kisaran 88.00%–89.50% dengan fluktuasi hanya sekitar 1.5%. Berbeda dengan sebagian "
     "temuan terdahulu yang melaporkan penurunan akurasi seiring membesarnya K, pada "
     "penelitian ini justru K=9 memberikan akurasi data uji tertinggi (89.50%) sekaligus "
     "rata-rata Cross-Validation tertinggi (83.75%). Kestabilan yang relatif tinggi ini "
     "kemungkinan disebabkan oleh penggunaan pembobotan distance, jumlah sampel yang besar "
     "(4000 sampel hasil augmentasi), serta dataset yang seimbang.")
para("Temuan ini melengkapi kajian Rachmawanto dan Hadi (2021) yang menyatakan bahwa "
     "performa KNN sangat sensitif terhadap pemilihan nilai K. Pada penelitian mereka di "
     "daun jagung, fluktuasi akurasi mencapai 15% (70%–85%); sedangkan pada penelitian ini "
     "fluktuasinya jauh lebih kecil (sekitar 1.5%). Selain itu, analisis standar deviasi "
     "Cross-Validation menunjukkan bahwa K kecil (K=1 dan K=3) memiliki kepekaan terhadap "
     "noise paling tinggi (std 4.44%), sedangkan K menengah (K=5 dan K=7) paling stabil "
     "(std 2.94%). Dengan mempertimbangkan akurasi tertinggi sekaligus stabilitas yang "
     "memadai, K=9 dipilih sebagai konfigurasi optimal.")
para("Penggunaan pembobotan distance juga menjelaskan pola unik pada Tabel 4.5, yaitu "
     "metrik yang identik antara K=1 dengan K=3 dan antara K=5 dengan K=7. Pada "
     "pembobotan ini, tetangga yang lebih jauh berkontribusi dengan bobot yang sangat "
     "kecil sehingga penambahan tetangga dalam rentang berdekatan tidak mengubah hasil "
     "voting berbobot — sebuah karakteristik yang membuat model lebih robust terhadap "
     "pemilihan K dibanding pembobotan uniform.")
spacer()

heading("5.3", "Implikasi Praktis dan Keterbatasan")
para("Dari sudut pandang implementasi praktis, model dengan akurasi 89.50% sudah cukup "
     "memadai untuk dijadikan sistem bantu pengambilan keputusan bagi petani sawi. Namun, "
     "terdapat beberapa catatan penting yang perlu diperhatikan:")
listnum([
    "Pada model terbaik K=9 masih terdapat False Negative sebanyak 36 sampel (sekitar "
    "9.28% dari citra hama), yang berarti sebagian kecil daun berhama masih dapat lolos "
    "terdeteksi sebagai sehat. Meskipun nilai ini relatif rendah (recall hama 90.72%), "
    "penerapan di lapangan tetap menuntut kombinasi dengan pengamatan manual berkala oleh "
    "petani agar penanganan hama tidak terlambat.",
    "Model ini bersifat biner (sehat vs berhama) dan belum mengidentifikasi jenis spesifik "
    "hama (misalnya ulat grayak vs ulat tritip). Pengembangan ke arah klasifikasi "
    "multi-kelas dapat menjadi arah penelitian lanjutan.",
    "Augmentasi rotasi telah diterapkan dan terbukti memperkaya keragaman data latih. "
    "Penambahan ragam augmentasi lain (perubahan skala, pencahayaan, dan pergeseran "
    "warna) berpotensi meningkatkan robustness model terhadap variasi kondisi lapangan "
    "yang lebih dinamis.",
    "Penggunaan pembagian data group-aware merupakan kekuatan metodologis penelitian ini "
    "karena mencegah kebocoran data dari augmentasi; konsekuensinya, estimasi "
    "Cross-Validation (83.75%) bersifat konservatif namun lebih jujur dibanding skema "
    "pembagian acak biasa.",
])

doc.add_page_break()

# =========================================================================
# BAB VI
# =========================================================================
bab("BAB VI")
bab("PENUTUP")
spacer()

heading("6.1", "Kesimpulan")
para("Berdasarkan hasil pengumpulan data, pengujian model, dan evaluasi yang telah "
     "dilakukan pada penelitian identifikasi hama sawi, maka dapat ditarik beberapa "
     "kesimpulan sebagai berikut:")
listnum([
    "Performa Model Identifikasi: Kombinasi metode ekstraksi fitur warna (HSV, 6 fitur) "
    "dan fitur tekstur (GLCM, 7 fitur pada sudut 0°) — total 13 fitur — menggunakan "
    "algoritma K-Nearest Neighbor terbukti andal dalam mengidentifikasi hama pada daun "
    "sawi. Model terbaik (K=9, pembobotan distance) berhasil mencapai akurasi data uji "
    "sebesar 89.50% dan rata-rata akurasi 5-Fold Group Cross-Validation sebesar 83.75%.",
    "Efektivitas Fitur: Penggabungan fitur warna dan tekstur secara komplementer "
    "memberikan representasi citra yang lebih kaya, sehingga performanya melampaui "
    "beberapa penelitian terdahulu di domain serupa yang hanya mengandalkan satu jenis "
    "fitur ekstraksi. Fitur tekstur seperti Contrast, Dissimilarity, dan Entropy "
    "menunjukkan daya pisah yang kuat antar-kelas.",
    "Konfigurasi Parameter Optimal: Melalui pendekatan Grid Search yang dipadukan dengan "
    "5-Fold Group Cross-Validation, ditemukan bahwa K=9 dengan pembobotan distance adalah "
    "konfigurasi yang paling optimal secara empiris untuk dataset hama sawi ini, karena "
    "unggul baik pada akurasi data uji (89.50%) maupun pada rata-rata Cross-Validation "
    "(83.75%).",
    "Validitas Metodologis: Penggunaan augmentasi rotasi (4000 sampel) yang dipadukan "
    "dengan pembagian data group-aware (StratifiedGroupKFold) memastikan tidak terjadi "
    "kebocoran data, sehingga akurasi yang dilaporkan merepresentasikan kemampuan "
    "generalisasi model yang sebenarnya.",
])
spacer()

heading("6.2", "Saran")
para("Berdasarkan kesimpulan dan keterbatasan model yang ditemukan selama proses "
     "penelitian, beberapa saran untuk pengembangan selanjutnya adalah sebagai berikut:")
listnum([
    "Pengembangan Klasifikasi Multi-Kelas: Model saat ini masih bersifat biner (daun "
    "sehat vs berhama) dan belum mampu mendeteksi spesies hama secara spesifik. Penelitian "
    "selanjutnya disarankan membangun model multi-kelas yang dapat membedakan langsung "
    "jenis hamanya (misalnya ulat grayak dengan ulat tritip).",
    "Pendampingan Pengamatan Manual: Masih terdapat tingkat False Negative pada model "
    "(sekitar 9.28% citra berhama lolos terdeteksi sebagai sehat). Oleh karena itu, "
    "penerapan teknologi ini di lapangan tetap harus dikombinasikan dengan pengamatan "
    "manual secara berkala oleh petani agar pengendalian hama tidak terlambat.",
    "Pengayaan Data dengan Augmentasi Lanjutan: Selain rotasi yang telah diterapkan, "
    "peneliti selanjutnya direkomendasikan menambahkan ragam augmentasi lain seperti "
    "penyesuaian skala, perubahan pencahayaan, dan pergeseran warna guna menekan kesalahan "
    "prediksi akibat variasi kondisi lapangan yang dinamis.",
    "Implementasi Sistem: Model yang telah divalidasi ini memiliki akurasi yang cukup "
    "kompetitif untuk diterapkan. Disarankan agar sistem prediksi ini diintegrasikan "
    "secara utuh ke dalam bentuk prototipe website cerdas real-time yang ramah guna bagi "
    "petani atau penyuluh pertanian, dengan memastikan pipeline pra-pengolahan dan "
    "ekstraksi fitur pada sistem identik dengan yang digunakan saat pelatihan model.",
])

doc.save(DOC_OUT)
print("Tersimpan:", DOC_OUT)
print("Total paragraf:", len(doc.paragraphs))
