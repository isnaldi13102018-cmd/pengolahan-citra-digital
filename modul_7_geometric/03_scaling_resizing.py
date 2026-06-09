import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 7: SCALING DAN RESIZING
# ============================================
print("=" * 50)
print("MODUL 7: SCALING DAN RESIZING")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
h, w = citra_rgb.shape[:2]
print(f"Dimensi asli: {h} x {w}")
# ============================================
# KONSEP SCALING
# ============================================
print("\n[KONSEP SCALING]")
print("-" * 40)
print("Scaling = mengubah ukuran gambar")
print("Metode interpolation menentukan kualitas hasil")
print("\nMetode Interpolation:")
print("- INTER_NEAREST: tercepat, kualitas terendah")
print("- INTER_LINEAR: standar, seimbang")
print("- INTER_CUBIC: lebih lambat, lebih halus")
print("- INTER_LANCZOS4: terbaik, paling lambat")
# ============================================
# SCALING DENGAN BERBAGAI FAKTOR
# ============================================
print("\n[SCALING DENGAN BERBAGAI FAKTOR]")
scale_factors = [(0.25, 0.25), (0.5, 0.5), (0.75, 0.75),
(1.5, 1.5), (2.0, 2.0), (0.5, 2.0)]
scaled_images = []
for fx, fy in scale_factors:
 w_baru = int(w * fx)
h_baru = int(h * fy)
scaled = cv2.resize(citra_rgb, (w_baru, h_baru),
interpolation=cv2.INTER_LINEAR)
scaled_images.append(scaled)
print("\n[PERBANDINGAN METODE INTERPOLASI]")
# Perbesar 5x untuk melihat perbedaan jelas
w_besar = w * 5
h_besar = h * 5
nearest = cv2.resize(citra_rgb, (w_besar, h_besar),
interpolation=cv2.INTER_NEAREST)
linear = cv2.resize(citra_rgb, (w_besar, h_besar),
interpolation=cv2.INTER_LINEAR)
cubic = cv2.resize(citra_rgb, (w_besar, h_besar), interpolation=cv2.INTER_CUBIC)
lanczos = cv2.resize(citra_rgb, (w_besar, h_besar),
interpolation=cv2.INTER_LANCZOS4)
# ============================================
# RESIZE KE UKURAN TERTENTU
# ============================================
print("\n[RESIZE KE UKURAN TERTENTU]")
ukuran_target = [(200, 200), (100, 300), (300, 100), (500, 500)]
resized_images = []
for target_w, target_h in ukuran_target:
 resized = cv2.resize(citra_rgb, (target_w, target_h),
interpolation=cv2.INTER_LINEAR)
resized_images.append(resized)
# ============================================
# TAMPILKAN HASIL SCALING
# ============================================
plt.figure(figsize=(15, 12))
plt.subplot(2, 4, 1)
plt.imshow(citra_rgb)
plt.title(f"Original ({w}x{h})")
plt.axis('off')
for i, ((fx, fy), img) in enumerate(zip(scale_factors, scaled_images), 2):
 plt.subplot(2, 4, i)
plt.imshow(img)
plt.title(f"Scale ({fx}, {fy})\n{img.shape[1]}x{img.shape[0]}")
plt.axis('off')
plt.suptitle("Scaling: Memperbesar/Memperkecil Gambar", fontsize=14)
plt.tight_layout()
plt.show()
plt.figure(figsize=(15, 10))
# Ambil sebagian kecil untuk detail
detail_region = slice(200, 300), slice(200, 300)
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb[detail_region])
plt.title("Original (detail)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(nearest[detail_region[0].start*5:detail_region[0].stop*5,
detail_region[1].start*5:detail_region[1].stop*5])
plt.title("INTER_NEAREST (kotak-kotak)")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(linear[detail_region[0].start*5:detail_region[0].stop*5,
detail_region[1].start*5:detail_region[1].stop*5])
plt.title("INTER_LINEAR (halus)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(cubic[detail_region[0].start*5:detail_region[0].stop*5,
detail_region[1].start*5:detail_region[1].stop*5])
plt.title("INTER_CUBIC (lebih halus)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(lanczos[detail_region[0].start*5:detail_region[0].stop*5,
detail_region[1].start*5:detail_region[1].stop*5])
plt.title("INTER_LANCZOS4 (terbaik)")
plt.axis('off')
plt.suptitle("Perbandingan Metode Interpolation (diperbesar 5x)", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# TAMPILKAN RESIZE KE UKURAN TERTENTU
# ============================================
plt.figure(figsize=(15, 8))
plt.subplot(2, 3, 1)
plt.imshow(citra_rgb)
plt.title(f"Original ({w}x{h})")
plt.axis('off')
for i, ((tw, th), img) in enumerate(zip(ukuran_target, resized_images), 2):
 plt.subplot(2, 3, i)
plt.imshow(img)
plt.title(f"Resize ke {tw}x{th}")
plt.axis('off')
plt.suptitle("Resize ke Ukuran Tertentu", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN SCALING & RESIZING]")
print("-" * 40)
print("INTER_NEAREST: tercepat, untuk gambar pixel art")
print("INTER_LINEAR: standar, untuk kebanyakan kasus")
print("INTER_CUBIC / INTER_LANCZOS4: untuk hasil terbaik")
print("\nTips:")
print("- Perkecil gambar: gunakan INTER_AREA (terbaik untuk downscale)")
print("- Perbesar gambar: gunakan INTER_LANCZOS4 atau INTER_CUBIC")
print("- Jangan perbesar gambar terlalu banyak (kualitas turun)")
print("\n✅ Modul 7 - Bagian 3 selesai!")