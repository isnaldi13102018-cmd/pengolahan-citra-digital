import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

# ============================================
# PROYEK 3: APLIKASI DETEKSI OBJEK LENGKAP
# ============================================

print("=" * 50)
print("PROYEK 3: APLIKASI DETEKSI OBJEK LENGKAP")
print("=" * 50)

# ============================================
# PREPROCESSING
# ============================================

def preprocess_image(gambar):
    gray = cv2.cvtColor(gambar, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(
        gray,
        (5, 5),
        0
    )

    ret, binary = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    if ret < 10:
        ret, binary = cv2.threshold(
            blur,
            127,
            255,
            cv2.THRESH_BINARY_INV
        )

    kernel = np.ones((3, 3), np.uint8)

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=2
    )

    binary = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    return gray, binary, ret


# ============================================
# DETEKSI OBJEK
# ============================================

def detect_objects(binary, min_area=500):

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    objects = []

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > min_area:

            perimeter = cv2.arcLength(
                cnt,
                True
            )

            x, y, w, h = cv2.boundingRect(cnt)

            (cx, cy), radius = cv2.minEnclosingCircle(cnt)

            approx = cv2.approxPolyDP(
                cnt,
                0.04 * perimeter,
                True
            )

            objects.append({
                'contour': cnt,
                'area': area,
                'perimeter': perimeter,
                'bbox': (x, y, w, h),
                'center': (int(cx), int(cy)),
                'radius': int(radius),
                'vertices': len(approx),
                'aspect_ratio': w / h if h > 0 else 0
            })

    return objects


# ============================================
# KLASIFIKASI BENTUK
# ============================================

def classify_shape(obj):

    vertices = obj['vertices']
    aspect_ratio = obj['aspect_ratio']
    area = obj['area']
    radius = obj['radius']

    if vertices == 3:
        return "Segitiga"

    elif vertices == 4:

        if 0.9 <= aspect_ratio <= 1.1:
            return "Persegi"

        return "Persegi Panjang"

    else:

        circle_area = np.pi * radius * radius

        if circle_area > 0:

            if area / circle_area > 0.8:
                return "Lingkaran"

        return "Lainnya"


# ============================================
# GAMBAR HASIL
# ============================================

def draw_results(gambar, objects):

    hasil = gambar.copy()

    colors = {
        'Lingkaran': (0, 255, 0),
        'Persegi': (255, 0, 0),
        'Persegi Panjang': (255, 255, 0),
        'Segitiga': (0, 0, 255),
        'Lainnya': (255, 0, 255)
    }

    for i, obj in enumerate(objects, 1):

        x, y, w, h = obj['bbox']
        center = obj['center']

        bentuk = classify_shape(obj)

        color = colors.get(
            bentuk,
            (0, 255, 255)
        )

        cv2.rectangle(
            hasil,
            (x, y),
            (x + w, y + h),
            color,
            2
        )

        cv2.circle(
            hasil,
            center,
            4,
            (0, 0, 255),
            -1
        )

        info = f"{i}. {bentuk}"

        cv2.putText(
            hasil,
            info,
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1
        )

    return hasil


# ============================================
# MEMUAT GAMBAR
# ============================================

print("\n[MEMUAT GAMBAR]")

citra = cv2.imread("../images/1.jpg")

if citra is None:

    print("Gambar tidak ditemukan, menggunakan gambar dummy...")

    citra = np.zeros(
        (500, 500, 3),
        dtype=np.uint8
    )

    cv2.circle(
        citra,
        (200, 200),
        80,
        (255, 255, 255),
        -1
    )

    cv2.rectangle(
        citra,
        (300, 300),
        (420, 380),
        (255, 255, 255),
        -1
    )

citra_rgb = cv2.cvtColor(
    citra,
    cv2.COLOR_BGR2RGB
)

print(
    f"Dimensi gambar: {citra.shape[1]} x {citra.shape[0]}"
)

# ============================================
# DETEKSI
# ============================================

gray, binary, threshold = preprocess_image(citra)

objects = detect_objects(
    binary,
    min_area=500
)

total_area = sum(
    obj['area']
    for obj in objects
)

print(f"Threshold : {threshold:.2f}")
print(f"Objek ditemukan : {len(objects)}")

# ============================================
# VISUALISASI
# ============================================

hasil = draw_results(
    citra_rgb,
    objects
)

plt.figure(figsize=(12, 8))

plt.subplot(221)
plt.imshow(citra_rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(222)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale")
plt.axis("off")

plt.subplot(223)
plt.imshow(binary, cmap="gray")
plt.title("Binary")
plt.axis("off")

plt.subplot(224)
plt.imshow(hasil)
plt.title(
    f"Hasil ({len(objects)} objek)"
)
plt.axis("off")

plt.tight_layout()
plt.show()

# ============================================
# SIMPAN HASIL
# ============================================

os.makedirs(
    "../hasil_output",
    exist_ok=True
)

cv2.imwrite(
    "../hasil_output/proyek_lengkap_hasil.jpg",
    cv2.cvtColor(
        hasil,
        cv2.COLOR_RGB2BGR
    )
)

print("\nHASIL BERHASIL DISIMPAN")
print(
    "../hasil_output/proyek_lengkap_hasil.jpg"
)