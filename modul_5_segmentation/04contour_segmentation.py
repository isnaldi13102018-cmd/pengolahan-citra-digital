import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 5: SEGMENTASI DENGAN KONTUR
# ============================================
print("=" * 50)
print("MODUL 5: SEGMENTASI BERDASARKAN KONTUR")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')
if citra_bgr is None:
 print("Membuat gambar dengan objek sederhana...")
citra = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.circle(citra_bgr, (200, 200), 100, (255, 255, 255), -1)
cv2.rectangle(citra_bgr, (50, 50), (150, 150), (200, 200, 200), -1)
citra = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2GRAY)
# ============================================
# LANGKAH SEGMENTASI DENGAN KONTUR
# ============================================
print("\n[LANGKAH-LANGKAH SEGMENTASI DENGAN KONTUR]")
print("1. Pre-processing (blur, thresholding)")
print("2. Cari kontur dengan cv2.findContours()")
print("3. Analisis setiap kontur (luas, posisi, dll)")
print("4. Ekstrak / tandai objek")
# ============================================
# PRE-PROCESSING
# ============================================
print("\n[PRE-PROCESSING]")
# Blur untuk mengurangi noise
blur = cv2.GaussianBlur(citra, (5, 5), 0)
# Thresholding untuk mendapatkan citra biner
# Gunakan Otsu untuk threshold otomatis
ret, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
print(f"Threshold Otsu: {ret:.2f}")
# ============================================
# FIND CONTOURS
# ============================================
print("\n[FIND CONTOURS]")
# Cari kontur
# RETR_EXTERNAL: hanya kontur luar
# RETR_TREE: semua kontur (termasuk lubang)
contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL,
cv2.CHAIN_APPROX_SIMPLE)
print(f"Jumlah kontur ditemukan: {len(contours)}")
# ============================================
# ANALISIS KONTUR
# ============================================
print("\n[ANALISIS SETIAP KONTUR]")
# Buat salinan gambar untuk digambar
citra_kontur = cv2.cvtColor(citra, cv2.COLOR_GRAY2RGB)
kontur_info = []
for i, cnt in enumerate(contours):
# Luas area
    area = cv2.contourArea(cnt)
# Perimeter (keliling)
    perimeter = cv2.arcLength(cnt, True)
# Bounding box (kotak pembatas)
    x, y, w, h = cv2.boundingRect(cnt)
# Aspek rasio
    aspect_ratio = w / h if h > 0 else 0
# Momen (pusat massa)
    M = cv2.moments(cnt)
    if M["m00"] != 0:
     cx = int(M["m10"] / M["m00"])
     cy = int(M["m01"] / M["m00"])
    else:
     cx, cy = 0, 0
kontur_info.append({
'index': i,
'area': area,
'perimeter': perimeter,
'bbox': (x, y, w, h),
'center': (cx, cy),
'aspect_ratio': aspect_ratio
})
print(f"Kontur {i}: area={area:.0f}, perimeter={perimeter:.1f}, pos=({cx},{cy})")
# ============================================
# VISUALISASI KONTUR
# ============================================
print("\n[VISUALISASI]")
# Gambar semua kontur
cv2.drawContours(citra_kontur, contours, -1, (0, 255, 0), 2)
for info in kontur_info:
 x, y, w, h = info['bbox']
cx, cy = info['center']
cv2.rectangle(citra_kontur, (x, y), (x+w, y+h), (255, 0, 0), 2)
cv2.circle(citra_kontur, (cx, cy), 5, (0, 0, 255), -1)
plt.figure(figsize=(15, 10))
plt.subplot(2, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(blur, cmap='gray')
plt.title("Gaussian Blur")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(binary, cmap='gray')
plt.title("Binary (Hasil Thresholding)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(citra_kontur)
plt.title("Kontur Terdeteksi\n(Hijau=Kontur, Biru=Box, Merah=Pusat)")
plt.axis('off')
plt.suptitle("Segmentasi dengan Deteksi Kontur", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# FILTER KONTUR BERDASARKAN LUAS
# ============================================
print("\n[FILTER KONTUR BERDASARKAN LUAS]")
# Filter kontur yang terlalu kecil (noise)
min_area = 500
kontur_besar = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
print(f"Kontur total: {len(contours)}")
print(f"Kontur dengan area > {min_area}: {len(kontur_besar)}")
# Visualisasi kontur yang sudah difilter
citra_filtered = cv2.cvtColor(citra, cv2.COLOR_GRAY2RGB)
cv2.drawContours(citra_filtered, kontur_besar, -1, (0, 255, 0), 2)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(citra_kontur)
plt.title("Semua Kontur")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(citra_filtered)
plt.title(f"Hanya Kontur dengan Area > {min_area}")
plt.axis('off')
plt.suptitle("Filtering Kontur Berdasarkan Luas", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN KONTUR]")
print("-" * 40)
print("✅ Kontur = batas luar objek dalam citra biner")
print("✅ Dapat dihitung luas, keliling, posisi pusat massa")
print("✅ Bisa difilter berdasarkan luas untuk menghilangkan noise")
print("✅ Berguna untuk: deteksi objek, penghitungan objek, inspeksi")
print("\n✅ Modul 5 - Bagian 4 selesai!")