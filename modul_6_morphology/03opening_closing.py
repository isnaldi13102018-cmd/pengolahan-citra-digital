import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 6: OPENING DAN CLOSING
# ============================================
print("=" * 50)
print("MODUL 6: OPENING DAN CLOSING")
print("=" * 50)
# ============================================
# MEMBUAT GAMBAR DENGAN NOISE
# ============================================
print("\n[MEMBUAT GAMBAR DENGAN NOISE]")
# Buat gambar dasar: kotak putih
gambar = np.zeros((200, 200), dtype=np.uint8)
cv2.rectangle(gambar, (50, 50), (150, 150), 255, -1)
# Tambahkan noise: titik putih kecil di luar (salt noise)
salt = np.random.random(gambar.shape) < 0.005
gambar[salt] = 255
# Tambahkan lubang kecil di dalam (pepper noise)
pepper = np.random.random(gambar.shape) < 0.005
gambar[pepper] = 0
print("Gambar: kotak putih dengan:")
print(" - Titik putih kecil di luar (salt noise)")
print(" - Lubang kecil di dalam (pepper noise)")
# Kernel
kernel = np.ones((5, 5), np.uint8)
# ============================================
# OPENING = EROSI + DILASI
# ============================================
print("\n[OPENING - Menghilangkan Noise di Luar Objek]")
print("Rumus: Opening = Dilasi(Erosi(gambar))")
print("Efek: menghilangkan titik putih kecil (noise) di luar objek")
opening = cv2.morphologyEx(gambar, cv2.MORPH_OPEN, kernel)
# Manual opening untuk verifikasi
eroded = cv2.erode(gambar, kernel, iterations=1)
opening_manual = cv2.dilate(eroded, kernel, iterations=1)
# ============================================
# CLOSING = DILASI + EROSI
# ============================================
print("\n[CLOSING - Menutup Lubang di Dalam Objek]")
print("Rumus: Closing = Erosi(Dilasi(gambar))")
print("Efek: menutup lubang kecil di dalam objek")
closing = cv2.morphologyEx(gambar, cv2.MORPH_CLOSE, kernel)
# Manual closing
dilated = cv2.dilate(gambar, kernel, iterations=1)
closing_manual = cv2.erode(dilated, kernel, iterations=1)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(gambar, cmap='gray')
plt.title("Original\n(kotak + noise titik & lubang)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(eroded, cmap='gray')
plt.title("Erosi (langkah 1 Opening)\n(noise hilang, kotak mengecil)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(opening, cmap='gray')
plt.title("OPENING\n(noise hilang, kotak normal)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(dilated, cmap='gray')
plt.title("Dilasi (langkah 1 Closing)\n(lubang menutup, kotak membesar)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(closing, cmap='gray')
plt.title("CLOSING\n(lubang tertutup, kotak normal)")
plt.axis('off')
plt.suptitle("Opening vs Closing: Membersihkan Gambar", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PERBANDINGAN HASIL]")
print("-" * 40)
print(f"Titik putih (salt) di luar: {'HILANG' if not np.any(opening[salt]) else
'MASIH ADA'}")
print(f"Lubang hitam (pepper) di dalam: {'TERTUTUP' if closing[pepper].sum() <
gambar[pepper].sum() else 'MASIH ADA'}")
# ============================================
# DEMO PADA GAMBAR ASLI DENGAN NOISE
# ============================================
print("\n[DEMO PADA GAMBAR ASLI DENGAN NOISE]")
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_gray = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# Thresholding
ret, binary = cv2.threshold(citra_gray, 127, 255, cv2.THRESH_BINARY)
# Tambahkan noise
noise = np.random.random(binary.shape)
binary_noise = binary.copy()
binary_noise[noise < 0.01] = 0 # pepper noise (lubang)
binary_noise[noise > 0.99] = 255 # salt noise (titik)
# Terapkan opening dan closing
kernel = np.ones((3, 3), np.uint8)
opening_result = cv2.morphologyEx(binary_noise, cv2.MORPH_OPEN, kernel)
closing_result = cv2.morphologyEx(binary_noise, cv2.MORPH_CLOSE, kernel)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(binary, cmap='gray')
plt.title("Binary (tanpa noise)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(binary_noise, cmap='gray')
plt.title("Binary dengan Noise\n(titik putih & lubang hitam)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(opening_result, cmap='gray')
plt.title("OPENING\n(noise titik putih hilang)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(closing_result, cmap='gray')
plt.title("CLOSING\n(lubang hitam tertutup)")
plt.axis('off')
plt.suptitle("Aplikasi Opening dan Closing pada Citra Asli", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN OPENING & CLOSING]")
print("-" * 40)
print("OPENING (Erosi → Dilasi):")
print(" ✅ Menghilangkan noise titik putih di luar objek")
print(" ✅ Memutuskan sambungan tipis antar objek")
print(" ❌ Tidak mempengaruhi lubang di dalam objek")
print("\nCLOSING (Dilasi → Erosi):")
print(" ✅ Menutup lubang kecil di dalam objek")
print(" ✅ Menyambung objek yang hampir menempel")
print(" ❌ Tidak mempengaruhi noise titik di luar objek")
print("\n✅ Modul 6 - Bagian 3 selesai!")
