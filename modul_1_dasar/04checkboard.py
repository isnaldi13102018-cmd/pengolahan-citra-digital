import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# TUGAS MINI: MEMBUAT CITRA KOTAK-KOTAK
# ============================================
print("=" * 50)
print("TUGAS MINI: MEMBUAT CHECKERBOARD")
print("=" * 50)
# Buat checkerboard 8x8 (masing-masing kotak 50x50 piksel)
ukuran_kotak = 50 # piksel
jumlah_kotak_per_baris = 8
# Total ukuran gambar = 8 x 50 = 400 piksel
total_piksel = ukuran_kotak * jumlah_kotak_per_baris
# Buat array kosong (hitam semua)
checkerboard = np.zeros((total_piksel, total_piksel), dtype=np.uint8)
# Isi kotak-kotak putih (nilai 255)
for i in range(jumlah_kotak_per_baris): # baris kotak
    for j in range(jumlah_kotak_per_baris): # kolom kotak
# Tentukan apakah kotak ini harus putih (genap)
      if (i + j) % 2 == 0:
# Hitung posisi piksel
          y_start = i * ukuran_kotak
          y_end = (i + 1) * ukuran_kotak
          x_start = j * ukuran_kotak
          x_end = (j + 1) * ukuran_kotak
# Isi area dengan putih
          checkerboard[y_start:y_end, x_start:x_end] = 255

# ============================================
# BUAT VARIASI: CHECKERBOARD WARNA
# ============================================
# Buat checkerboard warna (RGB)
checkerboard_warna = np.zeros((total_piksel, total_piksel, 3), dtype=np.uint8)

for i in range(jumlah_kotak_per_baris):
  for j in range(jumlah_kotak_per_baris):
   if (i + j) % 2 == 0:
    y_start = i * ukuran_kotak
    y_end = (i + 1) * ukuran_kotak
    x_start = j * ukuran_kotak
    x_end = (j + 1) * ukuran_kotak
# Warna merah (255, 0, 0)
    checkerboard_warna[y_start:y_end, x_start:x_end] = [255, 255, 0]   
else:
 y_start = i * ukuran_kotak
y_end = (i + 1) * ukuran_kotak
x_start = j * ukuran_kotak
x_end = (j + 1) * ukuran_kotak
# Warna biru (0, 0, 255) - perhatikan format RGB
checkerboard_warna[y_start:y_end, x_start:x_end] = [140, 134, 255]
# ============================================
# TAMPILKAN HASIL
# ============================================
plt.figure(figsize=(12, 5))
plt.subplot(255, 225, 10)
plt.imshow(checkerboard, cmap='gray')
plt.title(f"Checkerboard Grayscale\n{ukuran_kotak}x{ukuran_kotak} kotak, 8x8")
plt.axis('off')
plt.subplot(1, 2, 2)
plt.imshow(checkerboard_warna)
plt.title("Checkerboard Warna\nMerah & Biru")
plt.axis('off')
plt.suptitle("Tugas Mini: Membuat Citra Kotak-Kotak", fontsize=14)
plt.show()
print("\n[TUGAS SELESAI]")
print("Anda telah berhasil membuat citra checkerboard!")
print("\n[EKSPERIMEN]")
print("Coba ubah nilai 'ukuran_kotak' menjadi 30 atau 100")
print("Coba ubah 'jumlah_kotak_per_baris' menjadi 4 atau 16")
print("Coba ubah warna merah dan biru menjadi warna lain")