import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# TUGAS MODUL 7: PRAKTIK MANDIRI
# ============================================
print("=" * 50)
print("TUGAS MODUL 7")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
h, w = citra_rgb.shape[:2]
# ============================================
# TUGAS 1: Kombinasi Translasi, Rotasi, Scale
# ============================================
print("\n[TUGAS 1] Kombinasi Translasi + Rotasi + Scale")
# Buat transformasi sendiri
# Langkah: geser, putar, perbesar
M_translate = np.float32([[1, 0, 30], [0, 1, 30]])
M_rotate = cv2.getRotationMatrix2D((w/2, h/2), 20, 1.2)
# Kombinasi matriks (perkalian)
# Untuk affine, kita bisa gabungkan secara manual
M_combined = M_rotate.copy()
M_combined[0, 2] += 30
M_combined[1, 2] += 30
kombinasi = cv2.warpAffine(citra_rgb, M_combined, (w, h))
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(kombinasi)
plt.title("Kombinasi: Geser + Rotasi(20°) + Scale(1.2x)")
plt.axis('off')
plt.suptitle("TUGAS 1: Membuat Transformasi Kombinasi Sendiri", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Bagaimana cara menggabungkan transformasi?")
print("Jawab: Kalikan matriks transformasi secara berurutan")
print("(translasi → rotasi → scale)")
# ===================================
print("\n[TUGAS 2] Efek Zoom In pada Area Tertentu")
# Pilih area yang akan di-zoom (misal area wajah)
zoom_x, zoom_y = 200, 200
zoom_w, zoom_h = 150, 150
# Crop area
area_zoom = citra_rgb[zoom_y:zoom_y+zoom_h, zoom_x:zoom_x+zoom_w]
# Perbesar area
zoom_factor = 3
zoom_in = cv2.resize(area_zoom, (zoom_w*zoom_factor, zoom_h*zoom_factor),
interpolation=cv2.INTER_LANCZOS4)
# Tandai area yang di-zoom pada gambar asli
citra_tanda = citra_rgb.copy()
cv2.rectangle(citra_tanda, (zoom_x, zoom_y), (zoom_x+zoom_w, zoom_y+zoom_h),
(255, 0, 0), 3)
plt.figure(figsize=(15, 6))
plt.subplot(1, 3, 1)
plt.imshow(citra_tanda)
plt.title("Area Zoom (kotak biru)")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(area_zoom)
plt.title(f"Area Crop ({zoom_w}x{zoom_h})")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(zoom_in)
plt.title(f"Hasil Zoom {zoom_factor}x\n({zoom_w*zoom_factor}x{zoom_h*zoom_factor})")
plt.axis('off')
plt.suptitle("TUGAS 2: Membuat Efek Zoom In", fontsize=14)
plt.tight_layout()
plt.show()
print("\nPertanyaan: Apa yang terjadi pada kualitas gambar setelah zoom?")
print("Jawab: Kualitas menurun karena interpolasi")
# ============================================
# TUGAS 3: Membuat efek "Bingkai Foto" dengan Rotasi
# ============================================
print("\n[TUGAS 3] Efek Bingkai Foto (collage)")
# Buat 4 versi rotasi gambar
rotasi_0 = citra_rgb
rotasi_90 = cv2.rotate(citra_rgb, cv2.ROTATE_90_CLOCKWISE)
rotasi_180 = cv2.rotate(citra_rgb, cv2.ROTATE_180)
rotasi_270 = cv2.rotate(citra_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
# Resize agar ukuran sama
h_small = 150
w_small = 150
rotasi_0_small = cv2.resize(rotasi_0, (w_small, h_small))
rotasi_90_small = cv2.resize(rotasi_90, (w_small, h_small))
rotasi_180_small = cv2.resize(rotasi_180, (w_small, h_small))
rotasi_270_small = cv2.resize(rotasi_270, (w_small, h_small))
baris1 = np.hstack([rotasi_0_small, rotasi_90_small])
baris2 = np.hstack([rotasi_180_small, rotasi_270_small])
collage = np.vstack([baris1, baris2])
plt.figure(figsize=(10, 10))
plt.imshow(collage)
plt.title("TUGAS 3: Collage Foto dengan 4 Rotasi Berbeda")
plt.axis('off')
plt.show()
print("\nPertanyaan: Apa nama fungsi untuk rotasi 90/180/270 derajat?")
print("Jawab: cv2.rotate()")
# ============================================
# TUGAS 4: Simpan hasil transformasi terbaik
# ============================================
print("\n[TUGAS 4] Simpan Hasil Transformasi Terbaik")
# Buat efek "perspektif" yang menarik
pts_normal = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
pts_artistik = np.float32([[30, 50], [w-40, 30], [10, h-60], [w-20, h-40]])
M_artistik = cv2.getPerspectiveTransform(pts_normal, pts_artistik)
hasil_artistik = cv2.warpPerspective(citra_rgb, M_artistik, (w, h))
import os
os.makedirs('../hasil_output', exist_ok=True)
cv2.imwrite('../hasil_output/modul7_hasil_transformasi.jpg',
cv2.cvtColor(hasil_artistik, cv2.COLOR_RGB2BGR))
print ("✅ Hasil transformasi disimpan di:hasil_output/modul7_hasil_transformasi.jpg")
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(hasil_artistik)
plt.title("Hasil Transformasi Perspektif Artistik")
plt.axis('off')
plt.suptitle("TUGAS 4: Transformasi Terbaik", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# RINGKASAN MODUL 7
# ============================================
print("\n" + "=" * 50)
print("RINGKASAN MODUL 7")
print("=" * 50)
print("\n✅ Yang sudah dipelajari:")
print("1. Translasi (geser): M = [[1,0,dx],[0,1,dy]]")
print("2. Rotasi: cv2.getRotationMatrix2D(center, angle, scale)")
print("3. Scaling/Resizing: cv2.resize() dengan berbagai interpolation")
print("4. Affine Transform: rotasi + scale + shear + translasi")
print("5. Perspective Transform: ubah sudut pandang (4 titik)")
print("\n💡 Metode Interpolation:")
print("📌 INTER_NEAREST: tercepat, pixelated (untuk pixel art)")
print("📌 INTER_LINEAR: standar, seimbang (default)")
print("📌 INTER_CUBIC: lebih halus, lebih lambat")
print("📌 INTER_LANCZOS4: terbaik untuk upscale")
print("📌 INTER_AREA: terbaik untuk downscale")
print("\n💡 Tips:")
print("- Simpan matriks transformasi untuk digunakan kembali")
print("- Urutan transformasi penting (kiri ke kanan)")
print("- Perbesar ukuran output untuk hindari terpotong")
print("- Perspective transform membutuhkan 4 titik")
print("\n🎉 MODUL 7 SELESAI! 🎉")