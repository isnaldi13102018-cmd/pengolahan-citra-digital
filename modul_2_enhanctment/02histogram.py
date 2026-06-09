import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 2: HISTOGRAM CITRA
# ============================================
print("=" * 50)
print("MODUL 2: ANALISIS HISTOGRAM")
print("=" * 50)
# Baca gambar grayscale
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
citra_grayscale = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# MEMBUAT HISTOGRAM DENGAN OPENCV
# ============================================
# cv2.calcHist(images, channels, mask, histSize, ranges)
# images: gambar yang akan dihitung
# channels: channel yang digunakan ([0] untuk grayscale)
# mask: None (seluruh gambar)
# histSize: jumlah bin (256 untuk 0-255)
# ranges: rentang nilai (0-256)
histogram = cv2.calcHist([citra_grayscale], [0], None, [256], [0, 256])
# ============================================
# MEMBUAT HISTOGRAM DENGAN MATPLOTLIB (LEBIH MUDAH)
# ============================================
# Alternatif: matplotlib langsung menghitung histogram
plt.figure(figsize=(15, 10))
# Tampilkan gambar asli
plt.subplot(2, 3, 1)
plt.imshow(citra_grayscale, cmap='gray')
plt.title("Gambar Grayscale")
plt.axis('off')
# Tampilkan histogram dengan matplotlib
plt.subplot(2, 3, 2)
plt.hist(citra_grayscale.ravel(), bins=256, range=(0, 256), color='black')
plt.title("Histogram (Matplotlib)")
plt.xlabel("Nilai Intensitas (0-255)")
plt.ylabel("Jumlah Piksel")
plt.grid(True, alpha=0.3)
# Tampilkan histogram dengan OpenCV
plt.subplot(2, 3, 3)
plt.plot(histogram, color='black')
plt.title("Histogram (OpenCV)")
plt.xlabel("Nilai Intensitas (0-255)")
plt.ylabel("Jumlah Piksel")
plt.grid(True, alpha=0.3)
# ============================================
# INTERPRETASI HISTOGRAM
# ============================================
print("\n[INTERPRETASI HISTOGRAM]")
print("-" * 40)
# Analisis histogram
nilai_min = np.min(citra_grayscale)
nilai_max = np.max(citra_grayscale)
nilai_mean = np.mean(citra_grayscale)
nilai_median = np.median(citra_grayscale)
print(f"Nilai intensitas terendah: {nilai_min}")
print(f"Nilai intensitas tertinggi: {nilai_max}")
print(f"Rata-rata intensitas: {nilai_mean:.2f}")
print(f"Nilai tengah (median): {nilai_median:.2f}")
# Interpretasi
print("\n[INTERPRETASI]")
if nilai_mean < 85:
 print("➡️ Gambar cenderung GELAP (histogram bergeser ke kiri)")
elif nilai_mean > 170:
 print("➡️ Gambar cenderung TERANG (histogram bergeser ke kanan)")
else:
 print("➡️ Gambar memiliki kecerahan sedang")
# Hitung rentang (range) intensitas
rentang = nilai_max - nilai_min
if rentang < 100:
 print("➡️ Kontras RENDAH (histogram sempit/tidak menyebar)")
elif rentang > 200:
 print("➡️ Kontras TINGGI (histogram menyebar luas)")
else:
 print("➡️ Kontras sedang")
print("\n[PANDUAN]")
print("- Histogram bergeser ke kiri → gambar gelap")
print("- Histogram bergeser ke kanan → gambar terang")
print("- Histogram menyebar luas → kontras tinggi")
print("- Histogram sempit/mengumpul → kontras rendah")
# ============================================
# MEMBUAT GAMBAR DENGAN HISTOGRAM TERTENTU
# ============================================
# Buat gambar gelap (histogram ke kiri)
gambar_gelap = (citra_grayscale * 0.5).astype(np.uint8)
# Buat gambar terang (histogram ke kanan)
gambar_terang = np.clip(citra_grayscale * 1.5, 0, 255).astype(np.uint8)
# Buat gambar kontras rendah (nilai tengah semua)
gambar_kontras_rendah = np.full_like(citra_grayscale, 128)
# Hitung histogram masing-masing
hist_gelap = cv2.calcHist([gambar_gelap], [0], None, [256], [0, 256])
hist_terang = cv2.calcHist([gambar_terang], [0], None, [256], [0, 256])
hist_kontras_rendah = cv2.calcHist([gambar_kontras_rendah], [0], None, [256], [0,
256])
# Tampilkan perbandingan
plt.figure(figsize=(15, 10))
# Baris 1: Gambar gelap
plt.subplot(3, 2, 1)
plt.imshow(gambar_gelap, cmap='gray')
plt.title("Gambar Gelap (x0.5)")
plt.axis('off')
plt.subplot(3, 2, 2)
plt.plot(hist_gelap, color='black')
plt.title("Histogram Gambar Gelap (bergeser ke kiri)")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
# Baris 2: Gambar terang
plt.subplot(3, 2, 3)
plt.imshow(gambar_terang, cmap='gray')
plt.title("Gambar Terang (x1.5)")
plt.axis('off')
plt.subplot(3, 2, 4)
plt.plot(hist_terang, color='black')
plt.title("Histogram Gambar Terang (bergeser ke kanan)")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
# Baris 3: Kontras rendah
plt.subplot(3, 2, 5)
plt.imshow(gambar_kontras_rendah, cmap='gray')
plt.title("Gambar Kontras Rendah")
plt.axis('off')
plt.subplot(3, 2, 6)
plt.plot(hist_kontras_rendah, color='black')
plt.title("Histogram Kontras Rendah (sempit)")
plt.xlabel("Intensitas")
plt.ylabel("Frekuensi")
plt.grid(True, alpha=0.3)
plt.suptitle("Perbandingan Histogram Berbagai Jenis Gambar", fontsize=14)
plt.tight_layout()
plt.show()
print("\n✅ Modul 2 - Histogram selesai!") 
