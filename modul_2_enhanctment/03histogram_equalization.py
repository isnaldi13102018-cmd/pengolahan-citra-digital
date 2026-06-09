import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 2: HISTOGRAM EQUALIZATION
# ============================================
print("=" * 50)
print("MODUL 2: HISTOGRAM EQUALIZATION")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy dengan kontras rendah...")
citra = np.random.randint(80, 120, (300, 300, 3), dtype=np.uint8)
citra_grayscale = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
print(f"Dimensi gambar: {citra_grayscale.shape}")
print("\n[KONSEP]")
print("Histogram Equalization = menyebarkan nilai intensitas secara merata")
print("Tujuan: meningkatkan kontras secara otomatis")
print("Cocok untuk gambar yang terlalu gelap/terang/kontras rendah")
# ============================================
# APLIKASI HISTOGRAM EQUALIZATION
# ============================================
# 1. OpenCV method
citra_equalized = cv2.equalizeHist(citra_grayscale)
# 2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
# Versi yang lebih canggih, mencegah noise berlebihan
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
citra_clahe = clahe.apply(citra_grayscale)
# ============================================
# HITUNG HISTOGRAM
# ============================================
hist_asli = cv2.calcHist([citra_grayscale], [0], None, [256], [0, 256])
hist_equal = cv2.calcHist([citra_equalized], [0], None, [256], [0, 256])
hist_clahe = cv2.calcHist([citra_clahe], [0], None, [256], [0, 256])
# ============================================
# HITUNG STATISTIK
# ============================================
print("\n[STATISTIK SEBELUM vs SESUDAH]")
print("-" * 40)
mean_asli = np.mean(citra_grayscale)
mean_equal = np.mean(citra_equalized)
std_asli = np.std(citra_grayscale)
std_equal = np.std(citra_equalized)
print(f"Rata-rata intensitas (mean):")
print(f" Sebelum: {mean_asli:.2f}")
print(f" Sesudah: {mean_equal:.2f}")
print(f"\nStandar deviasi (penyebaran):")
print(f" Sebelum: {std_asli:.2f}")
print(f" Sesudah: {std_equal:.2f}")
if std_equal > std_asli:
 print("\n✅ Standar deviasi MENINGKAT → kontras lebih BAIK!")
else:
 print("\n⚠️ Standar deviasi menurun → cek hasil")
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 10))
# Baris 1: Gambar
plt.subplot(2, 3, 1)
plt.imshow(citra_grayscale, cmap='gray')
plt.title("1. Original\n(Kontras rendah/medium)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(citra_equalized, cmap='gray')
plt.title("2. Histogram Equalization\n(Kontras meningkat)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(citra_clahe, cmap='gray')
plt.title("3. CLAHE\n(Kontras adaptif)")
plt.axis('off')
# Baris 2: Histogram
plt.subplot(2, 3, 4)
plt.plot(hist_asli, color='black')
plt.title("Histogram Original")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
plt.subplot(2, 3, 5)
plt.plot(hist_equal, color='black')
plt.title("Histogram Setelah Equalization")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
plt.subplot(2, 3, 6)
plt.plot(hist_clahe, color='black')
plt.title("Histogram CLAHE")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
plt.suptitle("Perbandingan Histogram Equalization", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# DEMO: GAMBAR SANGAT GELAP
# ============================================
print("\n" + "=" * 50)
print("DEMO: MENERAPKAN PADA GAMBAR SANGAT GELAP")
print("=" * 50)
# Buat gambar sangat gelap
gambar_gelap = (citra_grayscale * 0.3).astype(np.uint8)
print("Membuat gambar gelap (dikalikan 0.3)...")
# Terapkan equalization
gambar_gelap_equal = cv2.equalizeHist(gambar_gelap)
# Tampilkan hasil
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(gambar_gelap, cmap='gray')
plt.title("Gambar Sangat Gelap")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(gambar_gelap_equal, cmap='gray')
plt.title("Setelah Histogram Equalization\n(Terlihat lebih jelas!)")
plt.axis('off')
# Histogram
hist_gelap = cv2.calcHist([gambar_gelap], [0], None, [256], [0, 256])
hist_gelap_equal = cv2.calcHist([gambar_gelap_equal], [0], None, [256], [0, 256])
plt.subplot(2, 2, 3)
plt.plot(hist_gelap, color='black')
plt.title("Histogram Gambar Gelap (bergeser ke kiri)")
plt.xlabel("Intensitas")
plt.grid(True, alpha=0.3)
plt.subplot(2, 2, 4)
plt.plot(hist_gelap_equal, color='black')
plt.title("Histogram Setelah Equalization (tersebar)")
plt.xlabel("Intensitas")
plt.grid(True, alpha=0.3)
plt.suptitle("Histogram Equalization pada Gambar Gelap", fontsize=14)
plt.tight_layout()
plt.show()
print("\n✅ KESIMPULAN:")
print("- Histogram Equalization sangat berguna untuk gambar gelap/terang/kontras rendah")
print("- CLAHE lebih baik untuk gambar dengan variasi lokal")
print("- Jangan gunakan jika gambar sudah memiliki kontras bagus")