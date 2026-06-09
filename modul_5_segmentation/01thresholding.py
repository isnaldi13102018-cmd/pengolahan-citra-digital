import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 5: THRESHOLDING SEDERHANA
# ============================================
print("=" * 50)
print("MODUL 5: THRESHOLDING (Segmentasi Berdasarkan Intensitas)")
print("=" * 50)
# Baca gambar grayscale
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
  print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
print(f"Dimensi gambar: {citra.shape}")
# ============================================
# KONSEP THRESHOLDING
# ============================================
print("\n[KONSEP THRESHOLDING]")
print("-" * 40)
print("Thresholding = mengubah gambar grayscale menjadi biner (hitam-putih)")
print("Rumus: jika piksel > T maka putih (255), selain itu hitam (0)")
print("T = nilai threshold (batas)")
# ============================================
# THRESHOLDING MANUAL DENGAN BERBAGAI NILAI T
# ============================================
print("\n[EKSPLORASI NILAI THRESHOLD]")
thresholds = [50, 100, 127, 150, 200]
hasil_threshold = []
for T in thresholds:
# Manual: buat citra biner
 biner = np.zeros_like(citra)
biner[citra > T] = 255
hasil_threshold.append(biner)
# ============================================
# THRESHOLDING DENGAN OPENCV
# ============================================
print("\n[THRESHOLDING DENGAN OPENCV]")
print("cv2.threshold(src, thresh, maxval, type)")
# Binary threshold (standar)
ret, binary = cv2.threshold(citra, 127, 255, cv2.THRESH_BINARY)
ret, binary_inv = cv2.threshold(citra, 127, 255, cv2.THRESH_BINARY_INV)
# Truncate (potong nilai di atas threshold)
ret, trunc = cv2.threshold(citra, 127, 255, cv2.THRESH_TRUNC)
# Tozero (nilai di bawah threshold jadi 0)
ret, tozero = cv2.threshold(citra, 127, 255, cv2.THRESH_TOZERO)
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 12))
# Original
plt.subplot(3, 4, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original Grayscale")
plt.axis('off')
# Variasi threshold
for i, (T, hasil) in enumerate(zip(thresholds, hasil_threshold), 2):
 plt.subplot(3, 4, i)
plt.imshow(hasil, cmap='gray')
plt.title(f"Threshold T={T}")
plt.axis('off')
# Jenis threshold OpenCV
plt.subplot(3, 4, 6)
plt.imshow(binary, cmap='gray')
plt.title("THRESH_BINARY (T=127)")
plt.axis('off')
plt.subplot(3, 4, 7)
plt.imshow(binary_inv, cmap='gray')
plt.title("THRESH_BINARY_INV")
plt.axis('off')
plt.subplot(3, 4, 8)
plt.imshow(trunc, cmap='gray')
plt.title("THRESH_TRUNC")
plt.axis('off')
plt.subplot(3, 4, 9)
plt.imshow(tozero, cmap='gray')
plt.title("THRESH_TOZERO")
plt.axis('off')
plt.suptitle("Thresholding: Mengubah Gambar Menjadi Biner", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[OTSU'S METHOD - THRESHOLD OTOMATIS]")
print("Otsu secara otomatis mencari nilai threshold terbaik")
print("Berdasarkan analisis histogram (meminimalkan variansi dalam kelas)")
# Otsu's thresholding
ret_otsu, binary_otsu = cv2.threshold(citra, 0, 255, cv2.THRESH_BINARY +
cv2.THRESH_OTSU)
print(f"Nilai threshold optimal (Otsu): {ret_otsu:.2f}")
# Visualisasi histogram dengan threshold Otsu
histogram = cv2.calcHist([citra], [0], None, [256], [0, 256])
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(histogram, color='black')
plt.axvline(x=ret_otsu, color='red', linestyle='--', linewidth=2, label=f'Otsu Threshold = {ret_otsu:.0f}')
plt.title("Histogram dengan Threshold Otsu")
plt.xlabel("Nilai Intensitas")
plt.ylabel("Jumlah Piksel")
plt.legend()
plt.grid(True, alpha=0.3)
plt.subplot(1, 2, 2)
plt.imshow(binary_otsu, cmap='gray')
plt.title(f"Hasil Otsu Thresholding\n(T={ret_otsu:.0f})")
plt.axis('off')
plt.suptitle("Otsu's Method: Threshold Optimal Otomatis", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN THRESHOLDING]")
print("-" * 40)
print("✅ Threshold rendah (T kecil): banyak area putih (terang)")
print("✅ Threshold tinggi (T besar): sedikit area putih")
print("✅ Otsu's method: mencari T optimal secara otomatis")
print("✅ Cocok untuk gambar dengan 2 kelompok intensitas (bimodal)")
print("\n✅ Modul 5 - Bagian 1 selesai!")