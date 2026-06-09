import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 2: BRIGHTNESS & CONTRAST
# ============================================
print("=" * 50)
print("MODUL 2: MENGATUR KECERAHAN DAN KONTRAST")
print("=" * 50)
# 1. Baca gambar grayscale
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
citra_grayscale = cv2.cvtColor (citra_bgr, cv2.COLOR_BGR2GRAY)
print(f"Dimensi gambar grayscale: {citra_grayscale.shape}")
# ============================================
# BRIGHTNESS (KECERAHAN)
# ============================================
print("\n[1. MENGATUR KECERAHAN - BRIGHTNESS]")
print("Brightness = menambah nilai konstan ke semua piksel")
print("Rumus: citra_terang = citra + nilai")
# Operasi brightness: menambah nilai konstan
# cv2.convertScaleAbs(src, alpha, beta)
# alpha = faktor kontras (1 = tidak berubah)
# beta = nilai yang ditambahkan (brightness)
cahaya_redup = cv2.convertScaleAbs(citra_grayscale, alpha=1, beta=-80) # Lebih gelap
cahaya_normal = cv2.convertScaleAbs(citra_grayscale, alpha=1, beta=0) # Original
cahaya_terang = cv2.convertScaleAbs(citra_grayscale, alpha=1, beta=80) # Lebih terang
cahaya_sangat_terang = cv2.convertScaleAbs(citra_grayscale, alpha=1, beta=150) # Sangat terang
# ============================================
# CONTRAST (KONTRAST)
# ============================================
print("\n[2. MENGATUR KONTRAST - CONTRAST]")
print("Contrast = mengalikan nilai piksel dengan faktor")
print("Rumus: citra_kontras = citra x alpha")
print("alpha > 1 = kontras meningkat")
print("0 < alpha < 1 = kontras menurun")
kontras_rendah = cv2.convertScaleAbs(citra_grayscale, alpha=0.5, beta=0) #Kontras rendah (abu-abu semua)
kontras_normal = cv2.convertScaleAbs(citra_grayscale, alpha=1, beta=0) #Original
kontras_tinggi = cv2.convertScaleAbs(citra_grayscale, alpha=1.5, beta=0) #Kontras tinggi
kontras_sangat_tinggi = cv2.convertScaleAbs(citra_grayscale, alpha=2.0,
beta=0) # Kontras sangat tinggi
# ============================================
# GABUNGAN BRIGHTNESS + CONTRAST
# ============================================
print("\n[3. GABUNGAN BRIGHTNESS & CONTRAST]")
print("Kombinasi keduanya memberikan efek yang lebih natural")
gabungan_cerah_kontras = cv2.convertScaleAbs(citra_grayscale, alpha=1.3, beta=50)
# ============================================
# TAMPILKAN HASIL BRIGHTNESS
# ============================================
plt.figure(figsize=(15, 10))
# Baris 1: Brightness
plt.subplot(2, 3, 1)
plt.imshow(cahaya_redup, cmap='gray')
plt.title(f"1. Lebih Gelap\n(brightness = -80)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(cahaya_normal, cmap='gray')
plt.title("2. Original\n(brightness = 0)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(cahaya_terang, cmap='gray')
plt.title(f"3. Lebih Terang\n(brightness = +80)")
plt.axis('off')
# Baris 2: Contrast
plt.subplot(2, 3, 4)
plt.imshow(kontras_rendah, cmap='gray')
plt.title(f"4. Kontras Rendah\n(alpha = 0.5)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(kontras_normal, cmap='gray')
plt.title("5. Original\n(alpha = 1)")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(kontras_tinggi, cmap='gray')
plt.title(f"6. Kontras Tinggi\n(alpha = 1.5)")
plt.axis('off')
plt.suptitle("Modul 2: Pengaruh Brightness dan Contrast", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# TAMPILKAN HASIL GABUNGAN
# ============================================
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(citra_grayscale, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(gabungan_cerah_kontras, cmap='gray')
plt.title(f"Gabungan: alpha=1.3, beta=50")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(cv2.convertScaleAbs(citra_grayscale, alpha=1.8, beta=100),
cmap='gray')
plt.title("Efek Ekstrim: alpha=1.8, beta=100")
plt.axis('off')
plt.suptitle("Kombinasi Brightness dan Contrast", fontsize=14)
plt.show()
# ============================================
# EKSPERIMEN DENGANGAN NILAI BERBEDA
# ============================================
print("\n" + "=" * 50)
print("EKSPERIMEN: Coba nilai brightness dan contrast berbeda!")
print("=" * 50)
print("\nSilakan ubah nilai 'alpha' dan 'beta' di kode untuk melihat efeknya:")
print("- alpha: 0.3 hingga 3.0 (di bawah 1 = kurang kontras, di atas 1 = lebih kontras)")
print("- beta: -150 hingga 150 (negatif = gelap, positif = terang)")