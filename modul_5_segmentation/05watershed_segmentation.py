import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 5: WATERSHED ALGORITHM
# ============================================
print("=" * 50)
print("MODUL 5: WATERSHED ALGORITHM")
print("=" * 50)
# Buat gambar dengan objek yang saling menempel
print("Membuat gambar dengan objek saling menempel...")
gambar_objek = np.zeros((400, 400, 3), dtype=np.uint8)
# Lingkaran yang saling menempel
cv2.circle(gambar_objek, (120, 200), 70, (255, 255, 255), -1)
cv2.circle(gambar_objek, (280, 200), 70, (255, 255, 255), -1)
cv2.circle(gambar_objek, (200, 280), 70, (255, 255, 255), -1)
# Tambahkan noise
noise = np.random.randint(0, 50, gambar_objek.shape, dtype=np.uint8)
gambar_objek = cv2.add(gambar_objek, noise)
citra = cv2.cvtColor(gambar_objek, cv2.COLOR_BGR2GRAY)
print("Objek: 3 lingkaran yang saling menempel")
# ============================================
# MASALAH: KONTUR TIDAK BISA MEMISAHKAN OBJEK MENEMPEL
# ============================================
print("\n[MASALAH DENGAN KONTUR]")
print("Kontur biasa tidak bisa memisahkan objek yang saling menempel")
# Thresholding sederhana
ret, binary = cv2.threshold(citra, 127, 255, cv2.THRESH_BINARY)
# Cari kontur
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
cv2.CHAIN_APPROX_SIMPLE)
print(f"Kontur ditemukan: {len(contours)} (seharusnya 3 objek)")
citra_kontur = cv2.cvtColor(citra, cv2.COLOR_GRAY2RGB)
cv2.drawContours(citra_kontur, contours, -1, (0, 255, 0), 2)
# ============================================
# WATERSHED ALGORITHM
# ============================================
print("\n[WATERSHED ALGORITHM]")
print("Algorithm untuk memisahkan objek yang saling menempel")
print("Konsep: seperti air yang mengalir ke lembah (basin)")
# Langkah 1: Pre-processing
blur = cv2.GaussianBlur(citra, (5, 5), 0)
# Langkah 2: Thresholding
ret, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# Langkah 3: Menentukan area pasti background dan foreground
# Dilasi untuk memperjelas background
kernel = np.ones((3, 3), np.uint8)
background = cv2.dilate(thresh, kernel, iterations=3)
dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)
ret, foreground = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255,
0)
foreground = np.uint8(foreground)
# Langkah 4: Area unknown (antara background dan foreground)
unknown = cv2.subtract(background, foreground)
# Langkah 5: Memberi label pada marker
ret, markers = cv2.connectedComponents(foreground)
# Tambah 1 agar background menjadi 1, bukan 0
markers = markers + 1
# Tandai area unknown dengan 0
markers[unknown == 255] = 0
# Langkah 6: Apply watershed
markers = cv2.watershed(gambar_objek, markers)
# ============================================
# VISUALISASI HASIL
# ============================================
# Warna untuk setiap objek yang terdeteksi
gambar_warna = cv2.cvtColor(citra, cv2.COLOR_GRAY2RGB)
gambar_watershed = gambar_warna.copy()
# Beri warna berbeda untuk setiap objek
gambar_watershed[markers == -1] = [0, 0, 255] # Garis batas (merah)
# Hitung jumlah objek (marker positif > 1)
objek_count = len(np.unique(markers)) - 2 # kurangi background dan unknown
print(f"Jumlah objek terdeteksi (Watershed): {objek_count}")
plt.figure(figsize=(15, 12))
plt.subplot(2, 3, 1)
plt.imshow(citra, cmap='gray')
plt.title("Original (3 objek saling menempel)")
plt.axis('off')
plt.subplot(2, 3, 2)
plt.imshow(binary, cmap='gray')
plt.title("Binary Threshold")
plt.axis('off')
plt.subplot(2, 3, 3)
plt.imshow(citra_kontur)
plt.title(f"Kontur Biasa: {len(contours)} objek\n(gagal memisahkan)")
plt.axis('off')
plt.subplot(2, 3, 4)
plt.imshow(background, cmap='gray')
plt.title("Background (dilasi)")
plt.axis('off')
plt.subplot(2, 3, 5)
plt.imshow(foreground, cmap='gray')
plt.title("Foreground (distance transform)")
plt.axis('off')
plt.subplot(2, 3, 6)
plt.imshow(gambar_watershed)
plt.title(f"Watershed: {objek_count} objek terpisah!\n(garis merah = batas pemisah)")
plt.axis('off')
plt.suptitle("Watershed Algorithm: Memisahkan Objek yang Menempel", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[KESIMPULAN WATERSHED]")
print("-" * 40)
print("✅ Watershed dapat memisahkan objek yang saling menempel")
print("✅ Menggunakan konsep 'air yang mengalir ke lembah'")
print("✅ Memerlukan marker (area pasti objek) sebagai input")
print("✅ Cocok untuk: sel-sel biologis, partikel, butiran beras")
print("\n✅ Modul 5 - Bagian 5 selesai!")
