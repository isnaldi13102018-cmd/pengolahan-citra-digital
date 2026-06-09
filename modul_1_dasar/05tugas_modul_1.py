import cv2
import matplotlib.pyplot as plt
import numpy as np
# Baca gambar
citra_rgb = cv2.imread('../images/1.jpg')
if citra_rgb is None:
 citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_rgb = cv2.cvtColor(citra_rgb, cv2.COLOR_BGR2RGB)
# ============================================
# LATIHAN 1: Perbedaan shape RGB vs Grayscale
# ============================================
print("\n[LATIHAN 1]")
citra_gray = cv2.cvtColor(citra_rgb, cv2.COLOR_BGR2GRAY)
print(f"Shape RGB: {citra_rgb.shape}")
print(f"Shape Grayscale: {citra_gray.shape}")
# ============================================
# LATIHAN 2: Crop 4 bagian sama besar
# ============================================
print("\n[LATIHAN 2]")
h, w = citra_rgb.shape[0], citra_rgb.shape[1]
tengah_h, tengah_w = h // 2, w // 2
kiri_atas = citra_rgb[0:tengah_h, 0:tengah_w]
kanan_atas = citra_rgb[0:tengah_h, tengah_w:w]
kiri_bawah = citra_rgb[tengah_h:h, 0:tengah_w]
kanan_bawah = citra_rgb[tengah_h:h, tengah_w:w]
plt.figure(figsize=(10, 10))
plt.subplot(2, 2, 1), plt.imshow(kiri_atas), plt.title("Kiri Atas"),
plt.axis('off')
plt.subplot(2, 2, 2), plt.imshow(kanan_atas), plt.title("Kanan Atas"),
plt.axis('off')
plt.subplot(2, 2, 3), plt.imshow(kiri_bawah), plt.title("Kiri Bawah"),
plt.axis('off')
plt.subplot(2, 2, 4), plt.imshow(kanan_bawah), plt.title("Kanan Bawah"),
plt.axis('off')
plt.suptitle("Hasil Crop 4 Bagian Sama Besar")
plt.show()
# ============================================
# LATIHAN 5: Gradien warna kiri ke kanan
# ============================================
print("\n[LATIHAN 5]")
gradien = np.zeros((300, 500, 3), dtype=np.uint8)
for x in range(500):
# Merah: proporsional terhadap x
 gradien[:, x, 0] = int(x * 255 / 500)
# Biru: kebalikan dari merah
gradien[:, x, 2] = 255 - int(x * 255 / 500)
plt.figure(figsize=(10, 3))
plt.imshow(gradien)
plt.title("Gradien Warna (Merah ke Biru)")
plt.axis('off')
plt.show()