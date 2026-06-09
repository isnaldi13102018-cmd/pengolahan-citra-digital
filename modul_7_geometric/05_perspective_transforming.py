import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 7: PERSPECTIVE TRANSFORMATION
# ============================================
print("=" * 50)
print("MODUL 7: PERSPECTIVE TRANSFORMATION")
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
# KONSEP PERSPECTIVE TRANSFORMATION
# ============================================
print("\n[KONSEP PERSPECTIVE TRANSFORMATION]")
print("-" * 40)
print("Perspective = mengubah sudut pandang (3D ke 2D)")
print("Memetakan 4 titik input ke 4 titik output")
print("Sifat: garis lurus tetap lurus (tapi tidak harus sejajar)")
# ============================================
# PERSPECTIVE UNTUK KOREKSI DOKUMEN
# ============================================
print("\n[PERSPECTIVE: KOREKSI DOKUMEN MIRING]")
# Buat gambar yang tampak miring (simulasi)
# Tentukan 4 titik sudut dokumen pada gambar miring
pts1 = np.float32([[50, 100], [300, 80], [30, 350], [350, 370]])
# Tentukan 4 titik tujuan (persegi panjang normal)
w_doc = 300
h_doc = 250
pts2 = np.float32([[0, 0], [w_doc, 0], [0, h_doc], [w_doc, h_doc]])
# Dapatkan matriks perspective
M = cv2.getPerspectiveTransform(pts1, pts2)
# Terapkan transformasi
perspective_doc = cv2.warpPerspective(citra_rgb, M, (w_doc, h_doc))
print("\n[VISUALISASI TRANSFORMASI]")
# Gambar titik-titik pada citra asli
citra_dengan_titik = citra_rgb.copy()
for (x, y) in pts1.astype(int):
 cv2.circle(citra_dengan_titik, (x, y), 8, (255, 0, 0), -1)
# ============================================
# PERSPECTIVE UNTUK EFEK "FLYING"
# ============================================
print("\n[PERSPECTIVE: EFEK FLYING/LAYANG-LAYANG]")
# Tujuan: membuat gambar tampak seperti layang-layang
pts1_normal = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
# Sudut tujuan yang membuat efek 3D
pts_flying = np.float32([[50, 50], [w-80, 80], [0, h-50], [w-50, h-100]])
M_flying = cv2.getPerspectiveTransform(pts1_normal, pts_flying)
flying = cv2.warpPerspective(citra_rgb, M_flying, (w, h))
# ============================================
# PERSPECTIVE UNTUK EFEK "FISH EYE" (SEDERHANA)
# ============================================
print("\n[PERSPECTIVE: EFEK PERSPECTIVE LANJUTAN]")
# Perspektif yang membuat gambar tampak melengkung
pts_curved = np.float32([[0, 0], [w, 0], [50, h], [w-50, h]])
M_curved = cv2.getPerspectiveTransform(pts1_normal, pts_curved)
curved = cv2.warpPerspective(citra_rgb, M_curved, (w, h))
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(citra_dengan_titik)
plt.title("Original dengan 4 Titik Referensi")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(perspective_doc)
plt.title("Hasil Koreksi Perspektif\n(dokumen menjadi normal)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(flying)
plt.title("Efek Flying/Layang-layang")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(curved)
plt.title("Efek Curved (Melengkung)")
plt.axis('off')
plt.suptitle("Perspective Transformation: Mengubah Sudut Pandang", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# DEMO: KOREKSI GAMBAR MIRING (SIMULASI)
# ============================================
print("\n[DEMO: KOREKSI GAMBAR MIRING SIMULASI]")
# Buat gambar yang dimiringkan secara artifisial
M_simulate = cv2.getPerspectiveTransform(pts1_normal, pts1)
simulasi_miring = cv2.warpPerspective(citra_rgb, M_simulate, (w, h))
# Koreksi kembali
M_correct = cv2.getPerspectiveTransform(pts1, pts1_normal)
terkoreksi = cv2.warpPerspective(simulasi_miring, M_correct, (w, h))
plt.figure(figsize=(15, 8))
plt.subplot(1, 3, 1)
plt.imshow(citra_rgb)
plt.title("Original (Normal)")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(simulasi_miring)
plt.title("Simulasi Gambar Miring")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(terkoreksi)
plt.title("Setelah Koreksi Perspektif\n(Kembali normal!)")
plt.axis('off')
plt.suptitle("Aplikasi: Koreksi Gambar Miring", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN PERSPECTIVE]")
print("-" * 40)
print("✅ Perspective = mengubah sudut pandang (3D)")
print("✅ Membutuhkan 4 titik referensi (bisa dari dokumen/foto)")
print("✅ Sangat berguna untuk koreksi scan dokumen miring")
print("✅ Juga untuk efek khusus (flying, curved, dll)")
print("\nAplikasi: scan dokumen, AR (augmented reality), foto produk")
print("\n✅ Modul 7 - Bagian 5 selesai!")
