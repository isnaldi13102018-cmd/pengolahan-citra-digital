import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# TUGAS MODUL 4: PRAKTIK MANDIRI
# ============================================
print("=" * 50)
print("TUGAS MODUL 4")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# TUGAS 1: Cari parameter Canny terbaik
# ============================================
print("\n[TUGAS 1] Mencari Parameter Canny Terbaik")
print("Silakan coba berbagai kombinasi (th1, th2)")
print("Rekomendasi: coba (30,90), (50,150), (70,180), (100,200)")
param_coba = [(30, 90), (50, 150), (70, 180), (100, 200)]
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original")
plt.axis('off')
for i, (th1, th2) in enumerate(param_coba, 2):
 canny = cv2.Canny(citra, th1, th2)
plt.subplot(2, 3, i)
plt.imshow(canny, cmap='gray')
plt.title(f"Canny (th1={th1}, th2={th2})")
plt.axis('off')
plt.suptitle("TUGAS 1: Eksplorasi Parameter Canny", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Parameter mana yang memberikan hasil terbaik?")
print("Jawab: th1=____, th2=____")
print("Mengapa? _________________________________")
# ============================================
# TUGAS 2: Deteksi tepi pada gambar ber-noise
# ============================================
print("\n[TUGAS 2] Deteksi Tepi pada Gambar Ber-Noise")
# Buat gambar dengan noise salt-and-pepper
citra_noise = citra.copy()
salt = np.random.random(citra.shape) < 0.02
pepper = np.random.random(citra.shape) < 0.02
citra_noise[salt] = 255
citra_noise[pepper] = 0
# Coba berbagai metode
sobel_noise = cv2.Sobel(citra_noise, cv2.CV_64F, 1, 1, ksize=3)
sobel_noise = np.clip(np.abs(sobel_noise), 0, 255).astype(np.uint8)
laplacian_noise = cv2.Laplacian(citra_noise, cv2.CV_64F)
laplacian_noise = np.clip(np.abs(laplacian_noise), 0, 255).astype(np.uint8)
canny_noise = cv2.Canny(citra_noise, 50, 150)
# Dengan preprocessing blur
blur = cv2.GaussianBlur(citra_noise, (5, 5), 0)
canny_preprocess = cv2.Canny(blur, 50, 150)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(citra_noise, cmap='gray')
plt.title("Gambar dengan Noise Salt-Pepper")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(sobel_noise, cmap='gray')
plt.title("Sobel (noise terdeteksi!)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(laplacian_noise, cmap='gray')
plt.title("Laplacian (sangat noise)") 
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(canny_noise, cmap='gray')
plt.title("Canny langsung (masih noise)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(blur, cmap='gray')
plt.title("Setelah Gaussian Blur 5x5")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(canny_preprocess, cmap='gray')
plt.title("Canny + Preprocessing (bersih!)")
plt.axis('off')
plt.suptitle("TUGAS 2: Menangani Noise pada Deteksi Tepi", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Metode mana yang paling efektif untuk gambar ber-noise?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 3: Kombinasi tepi dari berbagai metode
# ============================================
print("\n[TUGAS 3] Kombinasi Tepi dari Berbagai Metode")
# Hitung tepi dengan berbagai metode
canny1 = cv2.Canny(citra, 30, 90) # banyak tepi
canny2 = cv2.Canny(citra, 100, 200) # hanya tepi kuat
sobel_edge = cv2.Sobel(citra, cv2.CV_64F, 1, 1, ksize=3)
sobel_edge = np.clip(np.abs(sobel_edge), 0, 255).astype(np.uint8)
# Kombinasi: AND (tepi yang muncul di kedua metode)
kombinasi_and = cv2.bitwise_and(canny1, canny2)
# Kombinasi: OR (tepi dari salah satu metode)
kombinasi_or = cv2.bitwise_or(canny1, canny2)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(canny1, cmap='gray')
plt.title("Canny (low threshold)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(canny2, cmap='gray')
plt.title("Canny (high threshold)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(sobel_edge, cmap='gray')
plt.title("Sobel")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(kombinasi_and, cmap='gray')
plt.title("Kombinasi AND\n(tepi yang pasti)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(kombinasi_or, cmap='gray')
plt.title("Kombinasi OR\n(semua kemungkinan tepi)")
plt.axis('off')
plt.suptitle("TUGAS 3: Kombinasi Deteksi Tepi", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Kapan kombinasi AND berguna? Kapan kombinasi OR berguna?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 4: Simpan hasil terbaik
# ============================================
print("\n[TUGAS 4] Simpan Hasil Deteksi Tepi Terbaik")
# Pilih hasil terbaik (Canny dengan preprocessing optimal)
optimal_blur = cv2.GaussianBlur(citra, (5, 5), 0)
hasil_terbaik = cv2.Canny(optimal_blur, 50, 150)
import os
os.makedirs('../hasil_output', exist_ok=True)
cv2.imwrite('../hasil_output/modul4_hasil_tepi.jpg', hasil_terbaik)
print("✅ Hasil deteksi tepi disimpan di: hasil_output/modul4_hasil_tepi.jpg")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(hasil_terbaik, cmap='gray')
plt.title("Hasil Deteksi Tepi Terbaik\n(Canny + Gaussian Blur 5x5)")
plt.axis('off')
plt.show()
# ============================================
# RINGKASAN MODUL 4
# ============================================
print("\n" + "=" * 50)
print("RINGKASAN MODUL 4")
print("=" * 50)
print("\n✅ Yang sudah dipelajari:")
print("1. Konsep gradien dan tepi")
print("2. Operator Sobel (Gx = tepi vertikal, Gy = tepi horizontal)")
print("3. Operator Laplacian (turunan kedua, tanpa arah)")
print("4. Canny Edge Detection (metode terbaik, multi-tahap)")
print("5. Roberts Cross dan Prewitt (metode sederhana)")
print("6. Pengaruh parameter threshold dan blur")
print("7. Kombinasi berbagai metode deteksi tepi")
print("\n💡 Tips:")
print("- Gunakan Canny untuk hasil terbaik")
print("- Lakukan Gaussian Blur SEBELUM Canny untuk mengurangi noise")
print("- Threshold rendah = lebih banyak tepi (termasuk noise)")
print("- Threshold tinggi = hanya tepi terkuat")
print("- Sobel cocok untuk aplikasi real-time yang butuh arah tepi")
print("\n🎉 MODUL 4 SELESAI! 🎉")