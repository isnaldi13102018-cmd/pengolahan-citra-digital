import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 6: MORPHOLOGICAL GRADIENT
# ============================================
print("=" * 50)
print("MODUL 6: MORPHOLOGICAL GRADIENT")
print("=" * 50)
# ============================================
# APA ITU MORPHOLOGICAL GRADIENT?
# ============================================
print("\n[MORPHOLOGICAL GRADIENT]")
print("-" * 40)
print("Rumus: Gradient = Dilasi - Erosi")
print("Efek: Menampilkan 'tepi' dari objek")
print("Seperti deteksi tepi, tapi untuk citra biner")
# Buat gambar sederhana
gambar = np.zeros((200, 200), dtype=np.uint8)
cv2.circle(gambar, (100, 100), 60, 255, -1)
cv2.rectangle(gambar, (120, 120), (180, 180), 255, -1)
print("Gambar: lingkaran + persegi (saling tumpang tindih)")
# ============================================
# HITUNG GRADIENT
# ============================================
kernel = np.ones((5, 5), np.uint8)
# Operasi dasar
dilated = cv2.dilate(gambar, kernel, iterations=1)
eroded = cv2.erode(gambar, kernel, iterations=1)
# Gradient = Dilasi - Erosi
gradient = dilated - eroded
# Atau pakai fungsi bawaan
gradient_cv = cv2.morphologyEx(gambar, cv2.MORPH_GRADIENT, kernel)
# ============================================
# BERBAGAI JENIS GRADIENT
# ============================================
print("\n[BERBAGAI JENIS GRADIENT]")
# Internal gradient (original - erosi)
internal_gradient = gambar - eroded
# External gradient (dilasi - original)
external_gradient = dilated - gambar
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(gambar, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(eroded, cmap='gray')
plt.title("Erosi\n(objek mengecil)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(dilated, cmap='gray')
plt.title("Dilasi\n(objek membesar)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(gradient, cmap='gray')
plt.title("Morphological Gradient\n(Dilasi - Erosi)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(internal_gradient, cmap='gray')
plt.title("Internal Gradient\n(Original - Erosi)")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(external_gradient, cmap='gray')
plt.title("External Gradient\n(Dilasi - Original)")
plt.axis('off')
plt.suptitle("Morphological Gradient: Deteksi Tepi untuk Citra Biner",
fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# PERBANDINGAN DENGAN SOBEL
# ============================================
print("\n[PERBANDINGAN MORPHOLOGICAL GRADIENT vs SOBEL]")
# Baca gambar asli
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_gray = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# Thresholding
ret, binary = cv2.threshold(citra_gray, 127, 255, cv2.THRESH_BINARY)
# Morphological gradient
kernel = np.ones((3, 3), np.uint8)
morph_gradient = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, kernel)
# Sobel edge detection
sobel_x = cv2.Sobel(citra_gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(citra_gray, cv2.CV_64F, 0, 1, ksize=3)
sobel = np.sqrt(sobel_x**2 + sobel_y**2)
sobel = np.clip(sobel, 0, 255).astype(np.uint8)
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(citra_gray, cmap='gray')
plt.title("Original Grayscale")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(binary, cmap='gray')
plt.title("Binary (Threshold T=127)")
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(morph_gradient, cmap='gray')
plt.title("Morphological Gradient\n(tepi dari citra biner)")
plt.axis('off')
plt.subplot(2, 2, 4)
plt.imshow(sobel, cmap='gray')
plt.title("Sobel Edge Detection\n(tepi dari grayscale)")
plt.axis('off')
plt.suptitle("Morphological Gradient vs Sobel Edge Detection", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PERBANDINGAN]")
print("-" * 40)
print("Morphological Gradient:")
print(" - Input: citra BINER")
print(" - Output: tepi dengan ketebalan sesuai kernel")
print(" - Cepat, sederhana")
print("\nSobel Edge Detection:")
print(" - Input: citra GRAYSCALE")
print(" - Output: tepi berdasarkan gradien intensitas")
print(" - Lebih akurat untuk deteksi tepi halus")
print("\n✅ Modul 6 - Bagian 4 selesai!")