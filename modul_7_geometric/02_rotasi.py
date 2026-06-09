import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 7: ROTASI (MEMUTAR GAMBAR)
# ============================================
print("=" * 50)
print("MODUL 7: ROTASI - MEMUTAR GAMBAR")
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
# KONSEP ROTASI
# ============================================
print("\n[KONSEP ROTASI]")
print("-" * 40)
print("Rotasi = memutar gambar di sekitar titik pusat")
print("Rumus: M = cv2.getRotationMatrix2D(center, angle, scale)")
# ============================================
# ROTASI DENGAN BERBAGAI SUDUT
# ============================================
print("\n[ROTASI DENGAN BERBAGAI SUDUT]")
sudut = [15, 30, 45, 60, 90, 135, 180, 270]
rotasi_hasil = []
for angle in sudut:
# Dapatkan matriks rotasi (pusat di tengah gambar)
  M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
rotated = cv2.warpAffine(citra_rgb, M, (w, h))
rotasi_hasil.append(rotated)
# ============================================
# ROTASI DENGAN UKURAN OUTPUT YANG DIPERBESAR
# ============================================
print("\n[ROTASI DENGAN OUTPUT DIPERBESAR AGAR TIDAK TERPOTONG]")
# Hitung ukuran baru setelah rotasi
angle = 45
rad = np.radians(angle)
sin = np.sin(rad)
cos = np.cos(rad)
w_baru = int((h * abs(sin)) + (w * abs(cos)))
h_baru = int((h * abs(cos)) + (w * abs(sin)))
# Matriks rotasi dengan pusat di tengah
M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
# Sesuaikan matriks agar gambar tetap di tengah
M[0, 2] += (w_baru - w) / 2
M[1, 2] += (h_baru - h) / 2
rotasi_tidak_terpotong = cv2.warpAffine(citra_rgb, M, (w_baru, h_baru))
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
for i, (angle, hasil) in enumerate(zip(sudut[:5], rotasi_hasil[:5]), 2):
 plt.subplot(2, 3, i)
plt.imshow(hasil)
plt.title(f"Rotasi {angle}°")
plt.axis('off')
plt.suptitle("Rotasi Gambar dengan Berbagai Sudut", fontsize=14)
plt.tight_layout()
plt.show()
# Tampilkan rotasi 180° dan 270° serta yang tidak terpotong
plt.figure(figsize=(15, 8))
plt.subplot(1, 3, 1)
plt.imshow(rotasi_hasil[5]) # 135°
plt.title("Rotasi 135°")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(rotasi_hasil[6]) # 180°
plt.title("Rotasi 180°")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(rotasi_tidak_terpotong)
plt.title("Rotasi 45° (tidak terpotong)")
plt.axis('off')
plt.suptitle("Rotasi Lanjutan dan Output yang Diperbesar", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# ROTASI DENGAN SCALE (PEMBESARAN)
# ============================================
print("\n[ROTASI + SCALING]")
scale_values = [0.5, 0.75, 1.0, 1.25, 1.5]
plt.figure(figsize=(15, 8))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
for i, scale in enumerate(scale_values, 2):
  M = cv2.getRotationMatrix2D((w/2, h/2), 30, scale)
rotated_scaled = cv2.warpAffine(citra_rgb, M, (int(w*scale), int(h*scale)))
plt.subplot(2, 3, i)
plt.imshow(rotated_scaled)
plt.title(f"Rotasi 30°, Scale {scale}")
plt.axis('off')
plt.suptitle("Kombinasi Rotasi dan Scaling", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN ROTASI]")
print("-" * 40)
print("✅ Sudut positif = berlawanan arah jarum jam")
print("✅ Sudut negatif = searah jarum jam")
print("✅ Rotasi 90° dan 270° mengubah orientasi lebar x tinggi")
print("✅ Untuk menghindari terpotong, hitung ulang ukuran output")
print("✅ Scale > 1 = memperbesar, scale < 1 = memperkecil")
print("\n✅ Modul 7 - Bagian 2 selesai!")