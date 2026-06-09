import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# TUGAS MODUL 2: PRAKTIK MANDIRI
# ============================================
print("=" * 50)
print("TUGAS MODUL 2")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Buat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_grayscale = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# TUGAS 1: Cari kombinasi brightness & contrast optimal
# ============================================
print("\n[TUGAS 1] Cari kombinasi alpha dan beta terbaik")
print("Coba 5 kombinasi berbeda, pilih yang paling enak dipandang")
kombinasi = [
{"alpha": 1.2, "beta": 30, "nama": "Sedikit cerah & kontras"},
{"alpha": 0.8, "beta": 40, "nama": "Terang tapi kurang kontras"},
{"alpha": 1.5, "beta": -20, "nama": "Kontras tinggi, agak gelap"},
{"alpha": 1.0, "beta": 100, "nama": "Sangat terang"},
{"alpha": 1.8, "beta": 50, "nama": "Efek dramatis"},
]
plt.figure(figsize=(15, 10))
# Original
plt.subplot(2, 3, 1)
plt.imshow(citra_grayscale, cmap='gray')
plt.title("Original (Referensi)")
plt.axis('off')
# Coba setiap kombinasi
for i, k in enumerate(kombinasi, 2): hasil = cv2.convertScaleAbs(citra_grayscale, alpha=k["alpha"],
beta=k["beta"])
plt.subplot(2, 3, i)
plt.imshow(hasil, cmap='gray')
plt.title(f"{k['nama']}\n(alpha={k['alpha']}, beta={k['beta']})")
plt.axis('off')
plt.suptitle("TUGAS 1: Mencari Kombinasi Brightness & Contrast Terbaik",
fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Mana kombinasi yang paling bagus menurut Anda?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 2: Buat sendiri gambar dengan karakteristik tertentu
# ============================================
print("\n[TUGAS 2] Buat gambar dengan histogram yang Anda inginkan")
# Buat gambar kontras sangat rendah (abu-abu semua)
gambar_kontras_rendah = np.full_like(citra_grayscale, 128) + np.random.randint(-
20, 20, citra_grayscale.shape)
gambar_kontras_rendah = np.clip(gambar_kontras_rendah, 0, 255).astype(np.uint8)
# Buat gambar gelap
gambar_gelap = (citra_grayscale * 0.4).astype(np.uint8)
# Buat gambar terang
gambar_terang = np.clip(citra_grayscale * 1.8, 0, 255).astype(np.uint8)
# Terapkan histogram equalization
gambar_kontras_rendah_eq = cv2.equalizeHist(gambar_kontras_rendah)
gambar_gelap_eq = cv2.equalizeHist(gambar_gelap)
gambar_terang_eq = cv2.equalizeHist(gambar_terang)
# Tampilkan
plt.figure(figsize=(15, 10))
# Kontras rendah
plt.subplot(3, 2, 1)
plt.imshow(gambar_kontras_rendah, cmap='gray')
plt.title("Kontras Rendah")
plt.axis('off')
plt.subplot(3, 2, 2)
plt.imshow(gambar_kontras_rendah_eq, cmap='gray')
plt.title("Setelah Equalization")
plt.axis('off')
# Gelap
plt.subplot(3, 2, 3)
plt.imshow(gambar_gelap, cmap='gray')
plt.title("Gambar Gelap")
plt.axis('off')
plt.subplot(3, 2, 4)
plt.imshow(gambar_gelap_eq, cmap='gray')
plt.title("Setelah Equalization")
plt.axis('off')
# Terang
plt.subplot(3, 2, 5)
plt.imshow(gambar_terang, cmap='gray')
plt.title("Gambar Terang")
plt.axis('off')
plt.subplot(3, 2, 6)
plt.imshow(gambar_terang_eq, cmap='gray')
plt.title("Setelah Equalization")
plt.axis('off')
plt.suptitle("TUGAS 2: Efek Equalization pada Berbagai Jenis Gambar",
fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Kapan histogram equalization PALING BERMANFAAT?")
print("Jawab: _________________________________")
# ============================================
# TUGAS 3: Buat gambar gradien dan analisis
# ============================================
print("\n[TUGAS 3] Buat gambar gradien dan analisis histogramnya")
# Buat gradien horizontal (kiri gelap, kanan terang)
gradien_horizontal = np.zeros((300, 500), dtype=np.uint8)
for x in range(500): gradien_horizontal[:, x] = int(x * 255 / 500)
# Buat gradien vertikal (atas gelap, bawah terang)
gradien_vertikal = np.zeros((500, 300), dtype=np.uint8)
for y in range(500): gradien_vertikal[y, :] = int(y * 255 / 500)
plt.figure(figsize=(15, 8))
plt.subplot(2, 2, 1)
plt.imshow(gradien_horizontal, cmap='gray')
plt.title("Gradien Horizontal\n(kiri gelap → kanan terang)")
plt.axis('off')
plt.subplot(2, 2, 2)
hist = cv2.calcHist([gradien_horizontal], [0], None, [256], [0, 256])
plt.plot(hist, color='black')
plt.title("Histogram Gradien Horizontal\n(merata, bagus!)")
plt.xlabel("Intensitas")
plt.grid(True, alpha=0.3)
plt.subplot(2, 2, 3)
plt.imshow(gradien_vertikal, cmap='gray')
plt.title("Gradien Vertikal\n(atas gelap → bawah terang)")
plt.axis('off')
plt.subplot(2, 2, 4)
hist = cv2.calcHist([gradien_vertikal], [0], None, [256], [0, 256])
plt.plot(hist, color='black')
plt.title("Histogram Gradien Vertikal\n(juga merata!)")
plt.xlabel("Intensitas")
plt.grid(True, alpha=0.3)
plt.suptitle("TUGAS 3: Gradien dan Histogramnya", fontsize=14)
plt.tight_layout()
plt.show()
print("\nMengapa histogram gradien terlihat merata?")
print("Jawab: Karena setiap nilai intensitas muncul sama banyak!")
# ============================================
# TUGAS 4: Simpan hasil terbaik
# ============================================
print("\n[TUGAS 4] Simpan hasil enhancement terbaik")
# Pilih hasil terbaik (contoh: CLAHE)
hasil_terbaik = cv2.createCLAHE(clipLimit=2.0,
tileGridSize=(8,8)).apply(citra_grayscale)
# Simpan ke file
cv2.imwrite('../hasil_output/modul2_hasil_enhancement.jpg', hasil_terbaik)
print("✅ Hasil enhancement disimpan di: hasil_output/modul2_hasil_enhancement.jpg")
# ============================================
# RINGKASAN MODUL 2
# ============================================
print("\n" + "=" * 50)
print("RINGKASAN MODUL 2")
print("=" * 50)
print("\n✅ Yang sudah dipelajari:")
print("1. Brightness (kecerahan) → menambah nilai konstan (beta)")
print("2. Contrast (kontras) → mengalikan nilai (alpha)")
print("3. Histogram → grafik distribusi intensitas piksel")
print("4. Histogram Equalization → meningkatkan kontras otomatis")
print("5. CLAHE → versi adaptif dari histogram equalization")
print("\n💡 Tips:")
print("- Gunakan brightness untuk gambar terlalu gelap/terang")
print("- Gunakan contrast untuk gambar kurang tajam")
print("- Gunakan histogram equalization untuk gambar kontras rendah")
print("- Jangan over-processing! Gambar alami lebih enak dipandang")
print("\n🎉 MODUL 2 SELESAI! 🎉")