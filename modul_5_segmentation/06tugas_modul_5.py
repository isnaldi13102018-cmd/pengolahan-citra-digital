import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
# ============================================
# TUGAS MODUL 5: PRAKTIK MANDIRI
# ============================================
print("=" * 50)
print("TUGAS MODUL 5")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
citra_gray = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# TUGAS 1: Segmentasi Wajah dengan Thresholding
# ============================================
print("\n[TUGAS 1] Segmentasi Area Wajah dengan Thresholding")
# Eksperimen: coba threshold berbeda untuk mendapatkan area wajah
thresholds_wajah = [100, 120, 140, 160, 180]
hasil_wajah = []
for T in thresholds_wajah:_, thresh = cv2.threshold(citra_gray, T, 255, cv2.THRESH_BINARY)
hasil_wajah.append(thresh)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
for i, (T, hasil) in enumerate(zip(thresholds_wajah, hasil_wajah), 2):
 plt.subplot(2, 3, i)
plt.imshow(hasil, cmap='gray')
plt.title(f"Threshold T={T}")
plt.axis('off')
plt.suptitle("TUGAS 1: Mencari Threshold Optimal untuk Segmentasi Wajah",
fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Threshold berapa yang paling baik memisahkan wajah dari background?")
print("Jawab: T=____")
print("Mengapa? _________________________________")
# ============================================
# TUGAS 2: Segmentasi dengan K-Means (Ekstrak Warna Kulit)
# ============================================
print("\n[TUGAS 2] Ekstraksi Warna Kulit dengan K-Means")
h, w, c = citra_rgb.shape
piksel = citra_rgb.reshape(-1, 3)
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
labels = kmeans.fit_predict(piksel)
centroids = kmeans.cluster_centers_.astype(np.uint8)
# Identifikasi cluster yang mewakili warna kulit
# (perkiraan: warna kulit sekitar RGB (200, 150, 100))
warna_kulit = [200, 150, 100]
jarak = [np.linalg.norm(c - warna_kulit) for c in centroids]
cluster_kulit = np.argmin(jarak)
# Buat mask untuk warna kulit
mask = (labels == cluster_kulit).reshape(h, w)
kulit_only = np.zeros_like(citra_rgb)
kulit_only[mask] = citra_rgb[mask]
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(2, 2, 2)
# Tampilkan palet warna
palet = np.zeros((50, 5*50, 3), dtype=np.uint8)
for i, warna in enumerate(centroids):
 palet[:, i*50:(i+1)*50, :] = warna
plt.imshow(palet)
plt.title("Palet 5 Warna Dominan")
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(mask, cmap='gray')
plt.title(f"Mask Warna Kulit (Cluster {cluster_kulit})")
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(kulit_only)
plt.title("Ekstraksi Area Warna Kulit")
plt.axis('off')
plt.suptitle("TUGAS 2: Ekstraksi Warna Kulit dengan K-Means", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Apakah ekstraksi warna kulit berhasil?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 3: Deteksi dan Hitung Objek Sederhana
# ============================================
print("\n[TUGAS 3] Deteksi dan Hitung Objek")
# Buat gambar dengan beberapa bentuk sederhana
gambar_koin = np.zeros((300, 500, 3), dtype=np.uint8)
cv2.circle(gambar_koin, (100, 150), 40, (255, 255, 255), -1)
cv2.circle(gambar_koin, (200, 150), 35, (255, 255, 255), -1)
cv2.circle(gambar_koin, (300, 150), 45, (255, 255, 255), -1)
cv2.circle(gambar_koin, (400, 150), 30, (255, 255, 255), -1)
cv2.rectangle(gambar_koin, (50, 220), (150, 280), (255, 255, 255), -1)
gambar_koin_gray = cv2.cvtColor(gambar_koin, cv2.COLOR_BGR2GRAY)
# Segmentasi dan deteksi kontur
_, binary_koin = cv2.threshold(gambar_koin_gray, 127, 255, cv2.THRESH_BINARY)
contours_koin, _ = cv2.findContours(binary_koin, cv2.RETR_EXTERNAL,
cv2.CHAIN_APPROX_SIMPLE)
# Gambar hasil
hasil_koin = gambar_koin.copy()
for cnt in contours_koin:
 area = cv2.contourArea(cnt)
if area > 100: # Filter noise
 x, y, w, h = cv2.boundingRect(cnt)
cv2.rectangle(hasil_koin, (x, y), (x+w, y+h), (0, 255, 0), 2)
cv2.putText(hasil_koin, str(int(area)), (x, y-5),
cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(gambar_koin)
plt.title("Gambar Objek (4 lingkaran + 1 persegi)")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(hasil_koin)
plt.title(f"Deteksi Objek: {len(contours_koin)} objek\n(Luas area ditampilkan)")
plt.axis('off')
plt.show()
print(f"\nJumlah objek terdeteksi: {len(contours_koin)}")
print("Pertanyaan: Apakah semua objek terdeteksi dengan benar?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 4: Simpan hasil segmentasi terbaik
# ============================================
print("\n[TUGAS 4] Simpan Hasil Segmentasi Terbaik")
# Pilih hasil terbaik: K-Means K=5
kmeans_best = KMeans(n_clusters=5, random_state=42, n_init=10)
labels_best = kmeans_best.fit_predict(piksel)
segmented_best = kmeans_best.cluster_centers_[labels_best].reshape(h, w, 3).astype(np.uint8)
import os
os.makedirs('../hasil_output', exist_ok=True)
cv2.imwrite('../hasil_output/modul5_segmentasi_k5.jpg',
cv2.cvtColor(segmented_best, cv2.COLOR_RGB2BGR))
print("✅ Hasil segmentasi disimpan di: hasil_output/modul5_segmentasi_k5.jpg")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(segmented_best)
plt.title("Hasil Segmentasi Terbaik (K-Means K=5)")
plt.axis('off')
plt.show()

print("\n" + "=" * 50)
print("RINGKASAN MODUL 5")
print("=" * 50)
print("\n✅ Yang sudah dipelajari:")
print("1. Thresholding (global, Otsu, adaptive)")
print("2. K-Means Clustering (segmentasi berdasarkan warna)")
print("3. Kontur (deteksi batas objek)")
print("4. Watershed algorithm (memisahkan objek menempel)")
print("\n Tips Pemilihan Metode Segmentasi:")
print(" Pencahayaan merata, 2 warna → Thresholding + Otsu")
print(" Pencahayaan tidak merata → Adaptive Thresholding")
print(" Segmentasi berdasarkan warna → K-Means Clustering")
print(" Ekstraksi objek → Kontur + Filtering area")
print(" Objek saling menempel → Watershed algorithm")
print("\n MODUL 5 SELESAI! ")