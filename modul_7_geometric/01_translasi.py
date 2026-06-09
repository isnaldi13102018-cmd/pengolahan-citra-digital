import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 7: TRANSLASI (MENGGESER GAMBAR)
# ============================================
print("=" * 50)
print("MODUL 7: TRANSLASI - MENGGESER GAMBAR")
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
# KONSEP TRANSLASI
# ============================================
print("\n[KONSEP TRANSLASI]")
print("-" * 40)
print("Translasi = memindahkan gambar ke posisi baru")
print("Rumus: [x', y'] = [x, y] + [dx, dy]")
print("\nMatriks translasi 2x3:")
print("[[1, 0, dx],")
print(" [0, 1, dy]]")
# ============================================
# BERBAGAI JENIS TRANSLASI
# ============================================
print("\n[MEMBUAT MATRIKS TRANSLASI]")
# Translasi ke kanan 50 piksel
M_kanan = np.float32([[1, 0, 50], [0, 1, 0]])
print("\nGeser kanan 50 piksel:")
print(M_kanan)
# Translasi ke kiri 50 piksel
M_kiri = np.float32([[1, 0, -50], [0, 1, 0]])
print("\nGeser kiri 50 piksel:")
print(M_kiri)
M_bawah = np.float32([[1, 0, 0], [0, 1, 50]])
print("\nGeser bawah 50 piksel:")
print(M_bawah)
# Translasi ke kanan bawah (50, 50)
M_kanan_bawah = np.float32([[1, 0, 50], [0, 1, 50]])
# ============================================
# APLIKASIKAN TRANSLASI
# ============================================
print("\n[MENERAPKAN TRANSLASI]")
# cv2.warpAffine(src, M, dsize)
geser_kanan = cv2.warpAffine(citra_rgb, M_kanan, (w, h))
geser_kiri = cv2.warpAffine(citra_rgb, M_kiri, (w, h))
geser_bawah = cv2.warpAffine(citra_rgb, M_bawah, (w, h))
geser_kanan_bawah = cv2.warpAffine(citra_rgb, M_kanan_bawah, (w, h))
# ============================================
# TRANSLASI DENGAN UKURAN OUTPUT YANG DIPERBESAR
# ============================================
print("\n[TRANSLASI DENGAN OUTPUT DIPERBESAR]")
# Perbesar ukuran output agar gambar tidak terpotong
w_baru = w + 100
h_baru = h + 100
M_perbesar = np.float32([[1, 0, 50], [0, 1, 50]])
geser_dengan_padding = cv2.warpAffine(citra_rgb, M_perbesar, (w_baru, h_baru))
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(geser_kanan)
plt.title("Geser Kanan 50px")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(geser_kiri)
plt.title("Geser Kiri 50px\n(terpotong)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(geser_bawah)
plt.title("Geser Bawah 50px")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(geser_kanan_bawah)
plt.title("Geser Kanan+Bawah 50px")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(geser_dengan_padding)
plt.title("Geser + Padding\n(ukuran diperbesar)")
plt.axis('off')
plt.suptitle("Translasi: Menggeser Posisi Gambar", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# EKSPERIMEN DENGAN NILAI BERBEDA
# ============================================
print("\n[EKSPERIMEN: GESER DENGAN NILAI BERBEDA]")
nilai_geser = [(0, 0), (30, 30), (80, 20), (-50, 100), (100, -30)]
plt.figure(figsize=(15, 8))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original (0,0)")
plt.axis('off')
for i, (dx, dy) in enumerate(nilai_geser[1:], 2):
  M = np.float32([[1, 0, dx], [0, 1, dy]])
hasil = cv2.warpAffine(citra_rgb, M, (w, h))
plt.subplot(2, 3, i)
plt.imshow(hasil)
plt.title(f"Geser (dx={dx}, dy={dy})")
plt.axis('off')
plt.suptitle("Eksperimen: Berbagai Kombinasi Nilai Translasi", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN TRANSLASI]")
print("-" * 40)
print("✅ dx positif = geser kanan, negatif = geser kiri")
print("✅ dy positif = geser bawah, negatif = geser atas")
print("✅ Bagian yang keluar frame akan terpotong")
print("✅ Untuk menghindari potongan, perbesar ukuran output")
print("\n✅ Modul 7 - Bagian 1 selesai!")
