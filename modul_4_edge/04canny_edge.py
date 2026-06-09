import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 4: CANNY EDGE DETECTION
# ============================================
print("=" * 50)
print("MODUL 4: CANNY EDGE DETECTION")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
print("Canny adalah metode deteksi tepi TERBAIK dan TERPOPULER")
print("\nTahapan Canny:")
print("1. Gaussian Blur (menghilangkan noise)")
print("2. Hitung gradien (Sobel)")
print("3. Non-Maximum Suppression (menipiskan tepi)")
print("4. Hysteresis Thresholding (menyambungkan tepi)")
# ============================================
# APLIKASI CANNY DENGAN BERBAGAI PARAMETER
# ============================================
print("\n[EKSPLORASI PARAMETER CANNY]")
print("Parameter: threshold1 (lower) dan threshold2 (upper)")
# Canny default
canny_default = cv2.Canny(citra, 50, 150)
# Variasi threshold
thresholds = [
(30, 90), # rendah (banyak tepi)
(50, 150), # sedang (default)
(100, 200), # tinggi (tepi kuat saja)
(150, 250), # sangat tinggi (tepi paling kuat)
]
canny_results = []
for th1, th2 in thresholds:
 hasil = cv2.Canny(citra, th1, th2)
canny_results.append(hasil)
# ============================================
# PENGARUH BLUR SEBELUM CANNY
# ============================================
print("\n[PENGARUH BLUR SEBELUM CANNY]")
citra_blur_ringan = cv2.GaussianBlur(citra, (3, 3), 0)
citra_blur_sedang = cv2.GaussianBlur(citra, (5, 5), 0)
citra_blur_kuat = cv2.GaussianBlur(citra, (9, 9), 0)
canny_tanpa_blur = cv2.Canny(citra, 50, 150)
canny_blur_ringan = cv2.Canny(citra_blur_ringan, 50, 150)
canny_blur_sedang = cv2.Canny(citra_blur_sedang, 50, 150)
canny_blur_kuat = cv2.Canny(citra_blur_kuat, 50, 150)
# ============================================
# TAMPILKAN HASIL VARIASI THRESHOLD
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original")
plt.axis('off')
for i, (hasil, (th1, th2)) in enumerate(zip(canny_results, thresholds), 2):
 plt.subplot(2, 3, i)
plt.imshow(hasil, cmap='gray')
plt.title(f"Canny (th1={th1}, th2={th2})")
plt.axis('off')
plt.suptitle("Pengaruh Threshold pada Canny Edge Detection", fontsize=14)
plt.tight_layout()
plt.show()
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(canny_tanpa_blur, cmap='gray')
plt.title("Canny (tanpa blur)\n(noise terdeteksi sebagai tepi)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(canny_blur_ringan, cmap='gray')
plt.title("Canny (blur 3x3)\n(noise berkurang)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(canny_blur_sedang, cmap='gray')
plt.title("Canny (blur 5x5)\n(tepi lebih bersih)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(canny_blur_kuat, cmap='gray')
plt.title("Canny (blur 9x9)\n(tepi hilang, terlalu halus)")
plt.axis('off')
plt.suptitle("Pengaruh Gaussian Blur Sebelum Canny", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PENGARUH BLUR SEBELUM CANNY]")
print("-" * 40)
print("Tanpa blur: banyak noise, tepi tidak bersih")
print("Blur ringan (3x3): noise berkurang, tepi masih tajam")
print("Blur sedang (5x5): hasil optimal untuk banyak kasus")
print("Blur kuat (9x9): tepi halus, detail hilang")
# ============================================
# CANNY DENGAN APLIKASI REAL
# ============================================
print("\n[CANNY UNTUK APLIKASI NYATA]")
# Buat gambar dengan noise
noise = np.random.randint(-40, 40, citra.shape, dtype=np.int16)
citra_noise = np.clip(citra.astype(np.int16) + noise, 0, 255).astype(np.uint8)
# Canny dengan pre-processing optimal
blur_optimal = cv2.GaussianBlur(citra_noise, (5, 5), 0)
canny_optimal = cv2.Canny(blur_optimal, 50, 150)
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(citra_noise, cmap='gray')
plt.title("Gambar dengan Noise")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(cv2.Canny(citra_noise, 50, 150), cmap='gray')
plt.title("Canny Langsung (tanpa blur)\n(noice terdeteksi!)")
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(blur_optimal, cmap='gray')
plt.title("Setelah Gaussian Blur 5x5")
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(canny_optimal, cmap='gray')
plt.title("Canny dengan Pre-processing\n(tepi bersih!)")
plt.axis('off')
plt.suptitle("Praktik Terbaik: Blur Sebelum Canny", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PANDUAN PARAMETER CANNY]")
print("-" * 40)
print("Untuk gambar bersih: th1=50, th2=150")
print("Untuk gambar ber-noise: th1=100, th2=200 (lebih tinggi)")
print("Untuk detail halus: th1=30, th2=90 (lebih rendah)")
print("\nRasio th2 : th1 sekitar 2:1 hingga 3:1 umumnya optimal")
print("\n✅ Modul 4 - Bagian 4 selesai!")