import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 5: ADAPTIVE THRESHOLDING
# ============================================
print("=" * 50)
print("MODUL 5: ADAPTIVE THRESHOLDING")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# MENGAPA PERLU ADAPTIVE THRESHOLDING?
# ============================================
print("\n[MASALAH THRESHOLDING GLOBAL]")
print("Thresholding global (satu nilai T untuk seluruh gambar)")
print("Tidak cocok untuk gambar dengan pencahayaan tidak merata")
gradien = np.linspace(0.3, 1.5, citra.shape[1])
gradien_2d = np.tile(gradien, (citra.shape[0], 1))
citra_gradien = np.clip(citra.astype(np.float32) * gradien_2d, 0,
255).astype(np.uint8)
print("Membuat gambar dengan pencahayaan tidak merata...")
# Thresholding global pada gambar dengan pencahayaan tidak merata
ret_global, global_thresh = cv2.threshold(citra_gradien, 127, 255,
cv2.THRESH_BINARY)
# ============================================
# ADAPTIVE THRESHOLDING
# ============================================
print("\n[ADAPTIVE THRESHOLDING]")
print("Threshold berbeda untuk setiap region gambar")
print("Berdasarkan rata-rata atau median dari tetangga")
# Adaptive Mean (rata-rata tetangga)
adaptive_mean = cv2.adaptiveThreshold(
citra_gradien, 255,
cv2.ADAPTIVE_THRESH_MEAN_C,
cv2.THRESH_BINARY,
11, # block size (ukuran tetangga)
2 # constant (nilai dikurangi)
)
# Adaptive Gaussian (bobot berdasarkan Gaussian)
adaptive_gaussian = cv2.adaptiveThreshold(
citra_gradien, 255,
cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
cv2.THRESH_BINARY,
11, # block size
2 # constant
)
print("\n[PENGARUH BLOCK SIZE]")
block_sizes = [3, 11, 31, 51]
adaptive_variasi = []
for bs in block_sizes:
 hasil = cv2.adaptiveThreshold(
citra_gradien, 255,
cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
cv2.THRESH_BINARY,
bs, 2
)
adaptive_variasi.append(hasil)
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 14))
# Baris 1: Gambar asli dan masalah global threshold
plt.subplot(3, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original (Pencahayaan Normal)")
plt.axis('off')
plt.subplot(3, 3, 2)
plt.imshow(citra_gradien, cmap='gray')
plt.title("Dengan Gradien Pencahayaan\n(gelap kiri, terang kanan)")
plt.axis('off')
plt.subplot(3, 3, 3)
plt.imshow(global_thresh, cmap='gray')
plt.title("Global Threshold (GAGAL!)\n(kanan keputihan, kiri kehitaman)")
plt.axis('off')
# Baris 2: Adaptive thresholding
plt.subplot(3, 3, 4)
plt.imshow(adaptive_mean, cmap='gray')
plt.title("Adaptive Mean\n(berhasil merata)")
plt.axis('off')
plt.subplot(3, 3, 5)
plt.imshow(adaptive_gaussian, cmap='gray')
plt.title("Adaptive Gaussian\n(lebih halus)")
plt.axis('off')
for i, (bs, hasil) in enumerate(zip(block_sizes, adaptive_variasi)):
 plt.subplot(3, 3, 6 + i)
plt.imshow(hasil, cmap='gray')
plt.title(f"Block Size = {bs}")
plt.axis('off')
plt.suptitle("Adaptive Thresholding: Solusi untuk Pencahayaan Tidak Merata",
fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN ADAPTIVE THRESHOLDING]")
print("-" * 40)
print("✅ Mengatasi masalah pencahayaan tidak merata")
print("✅ Block size kecil: detail lebih halus, tapi lebih noise")
print("✅ Block size besar: lebih halus, tapi detail hilang")
print("✅ Adaptive Gaussian umumnya lebih baik dari Adaptive Mean")
print("\nParameter:")
print("- block size: ukuran tetangga (harus ganjil)")
print("- constant: nilai yang dikurangi dari rata-rata (C)")
print("\n✅ Modul 5 - Bagian 2 selesai!")