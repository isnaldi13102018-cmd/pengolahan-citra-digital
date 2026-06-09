import cv2
import matplotlib.pyplot as plt
import numpy as np
# ============================================
# BAGIAN 2: CROPPING (MEMOTONG GAMBAR)
# ============================================
print("=" * 50)
print("MODUL 1: CROPPING GAMBAR")
print("=" * 50)
# Baca gambar
citra_bgr = cv2.imread('../images/1.jpg')


if citra_bgr is None: 
   print("Membuat gambar dummy...")
citra = np.random.randint(0, 255, (400, 400, 3), dtype=np.uint8)
citra_bgr = cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB)
tinggi, lebar = citra_bgr.shape[0], citra_bgr.shape[1]
print(f"Dimensi asli: {tinggi} x {lebar} piksel")
# ============================================
# CROPPING: memotong dengan slicing array
# Format: gambar[baris_atas:baris_bawah, kolom_kiri:kolom_kanan]
# ============================================
# 1. Crop bagian tengah (25% sampai 75% dari ukuran)
print("\n[1. Crop bagian tengah]")
mulai_y = tinggi // 4 # mulai dari 25% dari atas
akhir_y = 3 * tinggi // 4 # sampai 75% dari atas
mulai_x = lebar // 4
akhir_x = 3 * lebar // 4
potongan_tengah = citra_bgr[mulai_y:akhir_y, mulai_x:akhir_x]
print(f"Ukuran potongan tengah: {potongan_tengah.shape[0]} x {potongan_tengah.shape[1]}")
# 2. Crop bagian wajah (jika gambar Lena - area sekitar 200:350, 200:350)
print("\n[2. Crop area wajah (perkiraan)]")
potongan_wajah = citra_bgr[200:350, 200:350]
print(f"Ukuran potongan wajah: {potongan_wajah.shape[0]} x {potongan_wajah.shape[1]}")
# 3. Crop bagian mata kiri (lebih kecil)
print("\n[3. Crop area mata kiri]")
potongan_mata = citra_bgr[240:280, 240:290]
print(f"Ukuran potongan mata: {potongan_mata.shape[0]} x {potongan_mata.shape[1]}")
# ============================================
# TAMPILKAN SEMUA HASIL
# ============================================
plt.figure(figsize=(12, 8))

# Gambar asli
plt.subplot(2, 2, 1)
plt.imshow(citra_bgr)
plt.title(f"1. Gambar Asli\n{tinggi} x {lebar}")
plt.axis('off')

# Potongan tengah
plt.subplot(2, 2, 2)
plt.imshow(potongan_tengah)
plt.title(f"2. Potongan Tengah\n{potongan_tengah.shape[0]} x{potongan_tengah.shape[1]}")
plt.axis('off')

# Potongan wajah
plt.subplot(2, 2, 3)
plt.imshow(potongan_wajah)
plt.title(f"3. Potongan Wajah\n{potongan_wajah.shape[0]} x {potongan_wajah.shape[1]}")
plt.axis('off')
# Potongan mata (diperbesar)
plt.subplot(2, 2, 4)
plt.imshow(potongan_mata)
plt.title(f"4. Potongan Mata (Detail)\n{potongan_mata.shape[0]} x {potongan_mata.shape[1]}")
plt.axis('off')
plt.suptitle("Modul 1: Cropping (Memotong Gambar)", fontsize=14)
plt.tight_layout()
plt.show()
# ============================================
# EKSPERIMEN: Coba crop dengan koordinat sendiri
# ============================================
print("\n" + "=" * 50)
print("EKSPERIMEN: Coba crop area berbeda!")
print("=" * 50)
print("Anda bisa mengubah nilai y1, y2, x1, x2 di bawah ini")
print("Contoh: crop area pojok kanan atas")
# Ganti nilai-nilai ini untuk mencoba crop area yang berbeda
y1, y2 = 70, 150 # baris atas dan bawah
x1, x2 = 50, 350 # kolom kiri dan kanan
print(f"\nMencoba crop area: y={y1}-{y2}, x={x1}-{x2}") 

if y2 <= tinggi and x2 <= lebar: 
    potongan_eksperimen = citra_bgr[y1:y2, x1:x2] 
    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
# Tandai area crop di gambar asli
    citra_tanda = citra_bgr.copy()
    cv2.rectangle(citra_tanda, (x1, y1), (x2, y2), (255, 0, 0), 2)
    plt.imshow(citra_tanda)
    plt.title("Area yang di-crop (kotak biru)")
    plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(potongan_eksperimen)
    plt.title(f"Hasil Crop\n{potongan_eksperimen.shape[0]} x {potongan_eksperimen.shape[1]}")
    plt.axis('off')
    plt.show()
else:
 print("ERROR: Koordinat crop melebihi ukuran gambar!")