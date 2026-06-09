import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 7: AFFINE TRANSFORMATION
# ============================================
print("=" * 50)
print("MODUL 7: AFFINE TRANSFORMATION")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
h, w = citra_rgb.shape[:2]
print(f"Dimensi gambar: {h} x {w}")
# ============================================
# KONSEP AFFINE TRANSFORMATION
# ============================================
print("\n[KONSEP AFFINE TRANSFORMATION]")
print("-" * 40)
print("Affine = transformasi linear (rotasi, scale, shear) + translasi")
print("Memetakan 3 titik input ke 3 titik output")
print("Sifat: garis sejajar tetap sejajar")
# ============================================
# AFFINE DENGAN 3 TITIK
# ============================================
print("\n[AFFINE DENGAN 3 TITIK]")
# Tentukan 3 titik pada gambar asli
pts1 = np.float32([[50, 50], [200, 50], [50, 200]])
# Tentukan 3 titik tujuan (untuk efek shear/miring)
pts2 = np.float32([[10, 100], [200, 50], [100, 250]])
# Dapatkan matriks affine
M = cv2.getAffineTransform(pts1, pts2)
# Terapkan transformasi
affine_3pts = cv2.warpAffine(citra_rgb, M, (w, h))
print("\n[AFFINE UNTUK SHEAR - MENINGKATKAN/MENINGKATKAN KIRI/KANAN]")
# Shear horizontal
M_shear_x = np.float32([[1, 0.5, 0], [0, 1, 0]])
shear_x = cv2.warpAffine(citra_rgb, M_shear_x, (int(w*1.5), h))
# Shear vertical
M_shear_y = np.float32([[1, 0, 0], [0.5, 1, 0]])
shear_y = cv2.warpAffine(citra_rgb, M_shear_y, (w, int(h*1.5)))
# ============================================
# AFFINE UNTUK REFLEKSI (MENCERMINKAN)
# ============================================
print("\n[AFFINE UNTUK REFLEKSI]")
# Refleksi horizontal (kiri-kanan)
M_reflect_h = np.float32([[-1, 0, w], [0, 1, 0]])
reflect_h = cv2.warpAffine(citra_rgb, M_reflect_h, (w, h))
# Refleksi vertikal (atas-bawah)
M_reflect_v = np.float32([[1, 0, 0], [0, -1, h]])
reflect_v = cv2.warpAffine(citra_rgb, M_reflect_v, (w, h))
# ============================================
# KOMBINASI AFFINE
# ============================================
print("\n[KOMBINASI TRANSFORMASI]")
# Gabungan: rotasi + shear + scale
M_combined = cv2.getRotationMatrix2D((w/2, h/2), 15, 1.2)
# Tambahkan shear
M_combined[0, 1] += 0.3
combined = cv2.warpAffine(citra_rgb, M_combined, (w, h))
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(affine_3pts)
plt.title("Affine dengan 3 Titik\n(efek miring)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(shear_x)
plt.title("Shear Horizontal")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(shear_y)
plt.title("Shear Vertical")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(reflect_h)
plt.title("Refleksi Horizontal\n(mirror kiri-kanan)")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(reflect_v)
plt.title("Refleksi Vertical\n(mirror atas-bawah)")
plt.axis('off')
plt.suptitle("Affine Transformation: Shear dan Refleksi", fontsize=14)
plt.tight_layout()
plt.show()
# Tampilkan kombinasi
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(combined)
plt.title("Kombinasi: Rotasi + Scale + Shear")
plt.axis('off')
plt.suptitle("Kombinasi Transformasi Affine", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN AFFINE]")
print("-" * 40)
print("✅ Affine mempertahankan garis sejajar")
print("✅ Shear = miringkan gambar")
print("✅ Refleksi = mirror/cermin")
print("✅ Kombinasi transformasi bisa dilakukan")
print("\nAplikasi: koreksi kemiringan dokumen, augmentasi data")
print("\n✅ Modul 7 - Bagian 4 selesai!")