import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 6: EROSI DAN DILASI
# ============================================
print("=" * 50)
print("MODUL 6: EROSI DAN DILASI")
print("=" * 50)
# ============================================
# MEMBUAT GAMBAR SEDERHANA UNTUK DEMO
# ============================================
print("\n[MEMBUAT GAMBAR DEMO]")
# Buat gambar biner sederhana
gambar = np.zeros((200, 200), dtype=np.uint8)
cv2.rectangle(gambar, (50, 50), (150, 150), 255, -1) # Kotak
cv2.circle(gambar, (100, 100), 40, 0, -1) # Lubang di tengah
print("Gambar: kotak putih 100x100 dengan lubang lingkaran di tengah")
# ============================================
# EROSI (Erosion)
# ============================================
print("\n[EROSI - Penipisan/Menghilangkan Piksel Batas]")
print("Rumus: piksel = 1 jika SEMUA tetangga dalam SE = 1")
print("Efek: objek mengecil, lubang membesar, noise hilang")
# Buat SE (kernel)
kernel = np.ones((5, 5), np.uint8)
# Erosi dengan berbagai iterasi
erosion_1 = cv2.erode(gambar, kernel, iterations=1)
erosion_3 = cv2.erode(gambar, kernel, iterations=3)
erosion_5 = cv2.erode(gambar, kernel, iterations=5)
erosion_10 = cv2.erode(gambar, kernel, iterations=10)
# ============================================
# DILASI (Dilation)
# ============================================
print("\n[DILASI - Penebalan/Menambah Piksel Batas]")
print("Rumus: piksel = 1 jika SATU tetangga dalam SE = 1")
print("Efek: objek membesar, lubang mengecil, sambung objek terputus")
# Dilasi dengan berbagai iterasi
dilation_1 = cv2.dilate(gambar, kernel, iterations=1)
dilation_3 = cv2.dilate(gambar, kernel, iterations=3)
dilation_5 = cv2.dilate(gambar, kernel, iterations=5)
dilation_10 = cv2.dilate(gambar, kernel, iterations=10)
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(18, 12))
# Original
plt.subplot(3, 4, 1)
plt.imshow(gambar, cmap='gray')
plt.title("Original (Kotak berlubang)")
plt.axis('off')
plt.subplot(3, 4, 2)
plt.imshow(erosion_1, cmap='gray')
plt.title("Erosi (iterasi=1)")
plt.axis('off')
plt.subplot(3, 4, 3)
plt.imshow(erosion_3, cmap='gray')
plt.title("Erosi (iterasi=3)")
plt.axis('off')
plt.subplot(3, 4, 4)
plt.imshow(erosion_5, cmap='gray')
plt.title("Erosi (iterasi=5)")
plt.axis('off')
plt.subplot(3, 4, 5)
plt.imshow(erosion_10, cmap='gray')
plt.title("Erosi (iterasi=10)\n(hampir hilang!)")
plt.axis('off')
# Dilasi
plt.subplot(3, 4, 6)
plt.imshow(dilation_1, cmap='gray')
plt.title("Dilasi (iterasi=1)")
plt.axis('off')
plt.subplot(3, 4, 7)
plt.imshow(dilation_3, cmap='gray')
plt.title("Dilasi (iterasi=3)")
plt.axis('off')
plt.subplot(3, 4, 8)
plt.imshow(dilation_5, cmap='gray')
plt.title("Dilasi (iterasi=5)")
plt.axis('off')
plt.subplot(3, 4, 9)
plt.imshow(dilation_10, cmap='gray')
plt.title("Dilasi (iterasi=10)\n(lubang mengecil)")
plt.axis('off')
plt.suptitle("Perbandingan Erosi vs Dilasi dengan Berbagai Iterasi", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# DEMO PADA GAMBAR ASLI (HASIL SEGMENTASI)
# ============================================
print("\n[DEMO PADA GAMBAR ASLI]")
# Baca gambar, buat binary sederhana
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_gray = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# Thresholding untuk mendapatkan binary
ret, binary = cv2.threshold(citra_gray, 127, 255, cv2.THRESH_BINARY)
# Terapkan erosi dan dilasi
eroded = cv2.erode(binary, kernel, iterations=1)
dilated = cv2.dilate(binary, kernel, iterations=1)
plt.figure(figsize=(15, 8))
plt.subplot(1, 4, 1)
plt.imshow(citra_gray, cmap='gray')
plt.title("Original Grayscale")
plt.axis('off')
plt.subplot(1, 4, 2)
plt.imshow(binary, cmap='gray')
plt.title("Binary (Threshold T=127)")
plt.axis('off')
plt.subplot(1, 4, 3)
plt.imshow(eroded, cmap='gray')
plt.title("Erosi\n(area putih mengecil)")
plt.axis('off')
plt.subplot(1, 4, 4)
plt.imshow(dilated, cmap='gray')
plt.title("Dilasi\n(area putih membesar)")
plt.axis('off')
plt.suptitle("Erosi dan Dilasi pada Citra Asli", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN EROSI & DILASI]")
print("-" * 40)
print("EROSI:")
print(" ✅ Menghilangkan 'noise' berupa titik putih kecil")
print(" ✅ Memisahkan objek yang saling menempel")
print(" ❌ Objek mengecil")
print("\nDILASI:")
print(" ✅ Menutup lubang kecil dalam objek")
print(" ✅ Menyambung objek yang hampir menempel")
print(" ❌ Objek membesar, noise ikut membesar")
print("\n✅ Modul 6 - Bagian 2 selesai!")