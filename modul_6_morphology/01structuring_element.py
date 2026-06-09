import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 6: STRUCTURING ELEMENT (KERNEL MORFOLOGI)
# ============================================
print("=" * 50)
print("MODUL 6: STRUCTURING ELEMENT")
print("=" * 50)
# ============================================
# APA ITU STRUCTURING ELEMENT?
# ============================================
print("\n[STRUCTURING ELEMENT - SE]")
print("-" * 40)
print("Structuring Element = kernel yang digunakan untuk operasi morfologi")
print("Bentuk SE menentukan efek operasi pada objek")
print("\nOperasi morfologi: SE 'berjalan' di atas gambar seperti konvolusi")
print("Tapi bukan perkalian, melainkan operasi logika (AND/OR)")
# ============================================
# MEMBUAT STRUCTURING ELEMENT DENGAN OPENCV
# ============================================
print("\n[MEMBUAT SE DENGAN cv2.getStructuringElement()]")
# Bentuk-bentuk SE
ukuran = (5, 5) # 5x5 piksel
# 1. Rectangle (persegi panjang)
se_rect = cv2.getStructuringElement(cv2.MORPH_RECT, ukuran)
print("\n1. Rectangle SE (5x5):")
print(se_rect)
# 2. Ellipse / Circle (lingkaran/elips)
se_ellipse = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, ukuran)
print("\n2. Ellipse SE (5x5):")
print(se_ellipse)
# 3. Cross (silang +)
se_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, ukuran)
print("\n3. Cross SE (5x5):")
print(se_cross)
# ============================================
# MEMBUAT SE CUSTOM SENDIRI
# ============================================
print("\n[SE CUSTOM - BUAT SENDIRI]")
# Diamond (wajik)
se_diamond = np.array([[0, 0, 1, 0, 0],
[0, 1, 1, 1, 0],
[1, 1, 1, 1, 1],
[0, 1, 1, 1, 0],
[0, 0, 1, 0, 0]], dtype=np.uint8)
print("\nDiamond SE (5x5):")
print(se_diamond)
# Horizontal line (garis horizontal)
se_horizontal = np.array([[0, 0, 0, 0, 0],
[1, 1, 1, 1, 1],
[0, 0, 0, 0, 0]], dtype=np.uint8)
print("\nHorizontal Line SE (3x5):")
print(se_horizontal)
# Vertical line (garis vertikal)
se_vertical = np.array([[0, 1, 0],
[0, 1, 0],
[0, 1, 0],
[0, 1, 0],
[0, 1, 0]], dtype=np.uint8)
print("\nVertical Line SE (5x3):")
print(se_vertical)
# ============================================
# VISUALISASI STRUCTURING ELEMENT
# ============================================
print("\n[VISUALISASI SE]")
# Fungsi untuk menampilkan SE sebagai gambar
def display_se(se, title):
    se_display = (se * 255).astype(np.uint8)
# Resize agar lebih besar (20x lebih besar)
    h, w = se_display.shape
    se_resized = cv2.resize(se_display, (w*30, h*30),
interpolation=cv2.INTER_NEAREST) 
    return se_resized
plt.figure(figsize=(15, 8))
# Rectangle
plt.subplot(2, 3, 1)
plt.imshow(display_se(se_rect, "Rectangle"), cmap='gray')
plt.title("Rectangle SE (5x5)")
plt.axis('off')
# Ellipse
plt.subplot(2, 3, 2)
plt.imshow(display_se(se_ellipse, "Ellipse"), cmap='gray')
plt.title("Ellipse SE (5x5)")
plt.axis('off')
# Cross
plt.subplot(2, 3, 3)
plt.imshow(display_se(se_cross, "Cross"), cmap='gray')
plt.title("Cross SE (5x5)")
plt.axis('off')
# Diamond (custom)
plt.subplot(2, 3, 4)
plt.imshow(display_se(se_diamond, "Diamond"), cmap='gray')
plt.title("Diamond SE Custom (5x5)")
plt.axis('off')
# Horizontal line
plt.subplot(2, 3, 5)
h, w = se_horizontal.shape
se_h_resized = cv2.resize((se_horizontal * 255).astype(np.uint8), (w*30, h*30),
interpolation=cv2.INTER_NEAREST)
plt.imshow(se_h_resized, cmap='gray')
plt.title("Horizontal Line SE (3x5)")
plt.axis('off')
# Vertical line
plt.subplot(2, 3, 6)
h, w = se_vertical.shape
se_v_resized = cv2.resize((se_vertical * 255).astype(np.uint8), (w*30, h*30),
interpolation=cv2.INTER_NEAREST)
plt.imshow(se_v_resized, cmap='gray')
plt.title("Vertical Line SE (5x3)")
plt.axis('off')
plt.suptitle("Berbagai Bentuk Structuring Element", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[PENJELASAN]")
print("-" * 40)
print("Rectangle SE: efek seragam ke segala arah")
print("Ellipse SE: efek melingkar, lebih natural")
print("Cross SE: efek hanya di 4 arah (atas, bawah, kiri, kanan)")
print("Diamond SE: efek ke semua arah tapi bobot lebih di tengah")
print("Horizontal/ Vertical Line: efek hanya ke satu arah tertentu")
print("\n✅ Modul 6 - Bagian 1 selesai!")