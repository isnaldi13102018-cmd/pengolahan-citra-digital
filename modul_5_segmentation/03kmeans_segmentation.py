import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
# ============================================
# MODUL 5: K-MEANS CLUSTERING SEGMENTATION
# ============================================
print("=" * 50)
print("MODUL 5: SEGMENTASI DENGAN K-MEANS CLUSTERING")
print("=" * 50)
# Baca gambar berwarna
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
print(f"Dimensi gambar: {citra_rgb.shape}")
# ============================================
# KONSEP K-MEANS UNTUK SEGMENTASI
# ============================================
print("\n[KONSEP K-MEANS CLUSTERING]")
print("-" * 40)
print("Setiap piksel memiliki 3 nilai (R, G, B) = titik dalam ruang 3D")
print("K-Means mengelompokkan piksel yang mirip ke dalam K klaster")
print("Setiap piksel diganti dengan warna pusat klusternya")
print("Hasil: gambar terbagi menjadi K warna dominan")
# ============================================
# PERSIAPAN DATA
# ============================================
# Ubah bentuk dari (H, W, 3) menjadi (H*W, 3)
h, w, c = citra_rgb.shape
piksel = citra_rgb.reshape(-1, 3)
print(f"\nJumlah piksel: {piksel.shape[0]}")
print(f"Setiap piksel memiliki {piksel.shape[1]} nilai (R,G,B)")
# ============================================
# K-MEANS DENGAN BERBAGAI NILAI K
# ============================================
print("\n[EKSPLORASI NILAI K (JUMLAH CLUSTER)]")
K_values = [2, 3, 4, 5, 6, 8, 10]
segmented_images = []
centroids_list = []
for K in K_values:
 print(f"Memproses K={K}...")
# Jalankan K-Means
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
labels = kmeans.fit_predict(piksel)
centroids = kmeans.cluster_centers_
# Rekonstruksi gambar
segmented = centroids[labels].reshape(h, w, 3).astype(np.uint8)
segmented_images.append(segmented)
centroids_list.append(centroids)
plt.figure(figsize=(18, 12))
# Original
plt.subplot(2, 4, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
# Hasil segmentasi untuk berbagai K
for i, (K, segmented) in enumerate(zip(K_values, segmented_images), 2):
 plt.subplot(2, 4, i)
plt.imshow(segmented)
plt.title(f"K-Means K={K}")
plt.axis('off')
plt.suptitle("Segmentasi dengan K-Means Clustering (Berbagai Nilai K)",
fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# ANALISIS WARNA DOMINAN
# ============================================
print("\n[ANALISIS WARNA DOMINAN]")
# Ambil hasil untuk K=5
kmeans_5 = KMeans(n_clusters=5, random_state=42, n_init=10)
labels_5 = kmeans_5.fit_predict(piksel)
centroids_5 = kmeans_5.cluster_centers_.astype(np.uint8)
# Hitung jumlah piksel per cluster
unique, counts = np.unique(labels_5, return_counts=True)
persentase = counts / counts.sum() * 100
# Urutkan berdasarkan persentase
sorted_idx = np.argsort(persentase)[::-1]
print("\nWarna dominan (K=5):")
for i, idx in enumerate(sorted_idx):
 warna = centroids_5[idx]
persen = persentase[idx]
print(f" {i+1}. RGB{warna} → {persen:.1f}% dari gambar")
# Visualisasi warna dominan
plt.figure(figsize=(12, 3))
# Buat bar warna
warna_bar = np.zeros((50, len(centroids_5), 3), dtype=np.uint8)
for i, warna in enumerate(centroids_5):
 warna_bar[:, i, :] = warna
plt.subplot(1, 2, 1)
plt.imshow(warna_bar)
plt.title("Palet Warna Dominan (K=5)")
plt.axis('off')
# Pie chart
plt.subplot(1, 2, 2)
plt.pie(counts, labels=[f"Cluster {i}" for i in range(len(centroids_5))],
colors=centroids_5/255, autopct='%1.1f%%')
plt.title("Proporsi Warna Dominan")
plt.tight_layout()
plt.show()
print("\n[PERBANDINGAN K-MEANS vs THRESHOLDING]")
# Thresholding sederhana (untuk perbandingan)
citra_gray = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
ret, thresh = cv2.threshold(citra_gray, 127, 255, cv2.THRESH_BINARY)
# K-Means dengan K=2 (setara dengan binary segmentation)
kmeans_2 = KMeans(n_clusters=2, random_state=42, n_init=10)
labels_2 = kmeans_2.fit_predict(piksel)
segmented_2 = kmeans_2.cluster_centers_[labels_2].reshape(h, w,
3).astype(np.uint8)
plt.figure(figsize=(12, 5))
plt.subplot(1, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(thresh, cmap='gray')
plt.title("Thresholding (Global)\nBerdasarkan intensitas saja")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(segmented_2)
plt.title("K-Means K=2\nBerdasarkan warna (R,G,B)")
plt.axis('off')
plt.suptitle("Perbandingan: Thresholding vs K-Means Clustering", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PERBANDINGAN]")
print("-" * 40)
print("Thresholding:")
print(" - Hanya berdasarkan intensitas (1 channel)")
print(" - Cepat, sederhana")
print(" - Tidak bisa memisahkan objek dengan intensitas sama")
print("\nK-Means Clustering:")
print(" - Berdasarkan warna (3 channel RGB)")
print(" - Lebih akurat untuk objek dengan warna berbeda")
print(" - Dapat memisahkan objek dengan intensitas sama tapi warna beda")
print("\n✅ Modul 5 - Bagian 3 selesai!")