import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# MODUL 6: APLIKASI MORFOLOGI
# ============================================
print("=" * 50)
print("MODUL 6: APLIKASI MORFOLOGI")
print("=" * 50)
# ============================================
# APLIKASI 1: MENGHILANGKAN GARIS TIPIS (HITAM)
# ============================================
print("\n[APLIKASI 1: MENGHILANGKAN GARIS TIPIS]")
# Buat gambar dengan garis tipis
gambar_garis = np.zeros((200, 200), dtype=np.uint8)
cv2.rectangle(gambar_garis, (50, 50), (150, 150), 255, -1)
cv2.line(gambar_garis, (20, 100), (180, 100), 0, 2) # Garis tipis horizontal
# Gunakan opening dengan kernel horizontal untuk menghilangkan garis
kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
opening_horizontal = cv2.morphologyEx(gambar_garis, cv2.MORPH_OPEN,
kernel_horizontal)
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(gambar_garis, cmap='gray')
plt.title("Original\n(kotak + garis tipis)")
plt.axis('off')
plt.subplot(1, 3, 2)
plt.imshow(kernel_horizontal, cmap='gray')
plt.title("Kernel Horizontal (1x5)")
plt.axis('off')
plt.subplot(1, 3, 3)
plt.imshow(opening_horizontal, cmap='gray')
plt.title("Opening Horizontal\n(garis horizontal hilang!)")
plt.axis('off')
plt.suptitle("Aplikasi: Menghilangkan Garis Tipis dengan Opening", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# APLIKASI 2: MENYAMBUNG OBJEK TERPUTUS
# ============================================
print("\n[APLIKASI 2: MENYAMBUNG OBJEK TERPUTUS]")
# Buat objek yang terputus
gambar_putus = np.zeros((200, 200), dtype=np.uint8)
cv2.circle(gambar_putus, (80, 100), 30, 255, -1)
cv2.circle(gambar_putus, (120, 100), 30, 255, -1)
# Ada celah antara dua lingkaran
# Gunakan closing untuk menyambung
kernel = np.ones((10, 10), np.uint8)
closing_putus = cv2.morphologyEx(gambar_putus, cv2.MORPH_CLOSE, kernel)
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(gambar_putus, cmap='gray')
plt.title("Objek Terputus\n(dua lingkaran terpisah)")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(kernel, cmap='gray')
plt.title("Kernel 10x10")
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(closing_putus, cmap='gray')
plt.title("CLOSING\n(lingkaran tersambung!)")
plt.axis('off')
plt.suptitle("Aplikasi: Menyambung Objek Terputus dengan Closing", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# APLIKASI 3: EKSTRAKSI KERANGKA (SKELETONIZATION)
# ============================================
print("\n[APLIKASI 3: EKSTRAKSI KERANGKA - SKELETON]")
# Buat bentuk sederhana
gambar_bentuk = np.zeros((200, 200), dtype=np.uint8)
cv2.rectangle(gambar_bentuk, (50, 50), (150, 150), 255, -1)
cv2.circle(gambar_bentuk, (100, 100), 40, 0, -1) # Lubang
# Skeletonization dengan erosi berulang
skeleton = np.zeros_like(gambar_bentuk)
temp = gambar_bentuk.copy()
kernel = np.ones((3, 3), np.uint8)
iterasi = 0
while True:
  eroded = cv2.erode(temp, kernel)
  opened = cv2.morphologyEx(eroded, cv2.MORPH_OPEN, kernel)
  skeleton_segment = eroded - opened
  skeleton = cv2.bitwise_or(skeleton, skeleton_segment)
  temp = eroded.copy()
  iterasi += 1
  if cv2.countNonZero(temp) == 0:
   break
print(f"Jumlah iterasi skeletonization: {iterasi}")
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(gambar_bentuk, cmap='gray')
plt.title("Original (kotak berlubang)")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(skeleton, cmap='gray')
plt.title("Skeleton / Kerangka\n(garis tengah objek)")
plt.axis('off')
plt.suptitle("Aplikasi: Ekstraksi Kerangka (Skeletonization)", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# APLIKASI 4: TOP HAT DAN BLACK HAT
# ============================================
print("\n[APLIKASI 4: TOP HAT DAN BLACK HAT]")
# Top Hat = Original - Opening (mengekstrak noise terang)
gambar = np.zeros((200, 200), dtype=np.uint8)
cv2.rectangle(gambar, (50, 50), (150, 150), 255, -1)
cv2.line(gambar, (20, 100), (180, 100), 0, 2)
tophat = cv2.morphologyEx(gambar, cv2.MORPH_TOPHAT, kernel)
# Black Hat = Closing - Original (mengekstrak lubang/lubang gelap)
blackhat = cv2.morphologyEx(gambar, cv2.MORPH_BLACKHAT, kernel)
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.imshow(gambar, cmap='gray')
plt.title("Original")
plt.axis('off')
plt.subplot(2, 2, 2)
plt.imshow(tophat, cmap='gray')
plt.title("Top Hat\n(mengekstrak noise terang)")
plt.axis('off')
plt.subplot(2, 2, 3)
plt.imshow(blackhat, cmap='gray')
plt.title("Black Hat\n(mengekstrak lubang gelap)")
plt.axis('off')
plt.suptitle("Aplikasi: Top Hat dan Black Hat", fontsize=14)
plt.tight_layout()
plt.show()
print("\n[APLIKASI MORFOLOGI DALAM DUNIA NYATA]")
print("-" * 40)
print("1. OCR (pengenalan teks): membersihkan noise dari teks")
print("2. Medis (citra sel/mikroskop): memisahkan sel yang menempel")
print("3. Industri (inspeksi produk): deteksi cacat")
print("4. Pengolahan dokumen: menghilangkan garis tabel")
print("5. Biometrik (sidik jari): menebalkan/minimal ridge")
print("\n✅ Modul 6 - Bagian 5 selesai!")