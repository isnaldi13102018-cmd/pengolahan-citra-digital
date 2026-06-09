import cv2
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import os


class ObjectDetector:
    def __init__(self, min_area=500, blur_ksize=(5, 5), morph_kernel=3):
        self.min_area = min_area
        self.blur_ksize = blur_ksize
        self.morph_kernel = morph_kernel

    def load_image(self, image_path):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {image_path}")

        self.image = image
        self.image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self.height, self.width = image.shape[:2]

    def preprocess(self):
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)

        blur = cv2.GaussianBlur(self.gray, self.blur_ksize, 0)

        ret, binary = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        if ret < 20:
            ret, binary = cv2.threshold(
                blur, 127, 255,
                cv2.THRESH_BINARY_INV
            )

        kernel = np.ones(
            (self.morph_kernel, self.morph_kernel),
            np.uint8
        )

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

        self.binary = binary
        self.threshold = ret

    def detect_objects(self):
        contours, _ = cv2.findContours(
            self.binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        self.objects = []

        for cnt in contours:
            area = cv2.contourArea(cnt)

            if area <= self.min_area:
                continue

            perimeter = cv2.arcLength(cnt, True)
            x, y, w, h = cv2.boundingRect(cnt)
            (cx, cy), radius = cv2.minEnclosingCircle(cnt)

            approx = cv2.approxPolyDP(
                cnt,
                0.04 * perimeter,
                True
            )

            solidity = area / (w * h) if (w * h) > 0 else 0

            self.objects.append({
                "contour": cnt,
                "area": area,
                "perimeter": perimeter,
                "bbox": (x, y, w, h),
                "center": (int(cx), int(cy)),
                "radius": int(radius),
                "vertices": len(approx),
                "aspect_ratio": w / h if h > 0 else 0,
                "solidity": solidity
            })

    def classify_shape(self, obj):
        vertices = obj["vertices"]
        aspect = obj["aspect_ratio"]
        area = obj["area"]
        radius = obj["radius"]
        solidity = obj["solidity"]

        if vertices == 3:
            return "Segitiga"

        if vertices == 4:
            if 0.9 <= aspect <= 1.1:
                return "Persegi"
            return "Persegi Panjang"

        if vertices == 5:
            return "Pentagon"

        circle_area = np.pi * radius * radius

        if circle_area > 0 and area / circle_area > 0.8 and solidity > 0.85:
            return "Lingkaran"

        return "Bentuk Lain"

    def analyze(self):
        self.shapes = {}
        self.total_area = 0

        for obj in self.objects:
            shape = self.classify_shape(obj)
            obj["shape"] = shape

            self.shapes[shape] = self.shapes.get(shape, 0) + 1
            self.total_area += obj["area"]

        self.avg_area = (
            self.total_area / len(self.objects)
            if self.objects else 0
        )

    def draw_results(self):
        result = self.image_rgb.copy()

        colors = {
            "Lingkaran": (0, 255, 0),
            "Persegi": (255, 0, 0),
            "Persegi Panjang": (255, 255, 0),
            "Segitiga": (0, 0, 255),
            "Pentagon": (128, 0, 255),
            "Bentuk Lain": (255, 0, 255)
        }

        for i, obj in enumerate(self.objects, start=1):
            x, y, w, h = obj["bbox"]
            center = obj["center"]
            shape = obj["shape"]

            color = colors.get(shape, (0, 255, 255))

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.circle(result, center, 4, (255, 255, 255), -1)

            cv2.putText(
                result,
                f"{i}. {shape}",
                (x, max(20, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1
            )

        self.result = result

    def show_results(self):
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].imshow(self.image_rgb)
        axes[0, 0].set_title("Original")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(self.gray, cmap="gray")
        axes[0, 1].set_title("Grayscale")
        axes[0, 1].axis("off")

        axes[1, 0].imshow(self.binary, cmap="gray")
        axes[1, 0].set_title(f"Binary (T={self.threshold:.0f})")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(self.result)
        axes[1, 1].set_title(f"Hasil ({len(self.objects)} objek)")
        axes[1, 1].axis("off")

        plt.tight_layout()
        plt.show()

    def save_result(self):
        os.makedirs("../hasil_output", exist_ok=True)

        cv2.imwrite(
            "../hasil_output/proyek_akhir_final.jpg",
            cv2.cvtColor(self.result, cv2.COLOR_RGB2BGR)
        )

    def generate_report(self):
        print("\n" + "=" * 60)
        print("LAPORAN DETEKSI")
        print("=" * 60)
        print("Waktu :", datetime.now())
        print("Ukuran:", self.width, "x", self.height)
        print("Threshold:", round(float(self.threshold), 2))
        print("Objek:", len(self.objects))
        print("Total Area:", round(self.total_area, 2))

        for i, obj in enumerate(self.objects, start=1):
            print(
                f"{i}. {obj['shape']} | Area={obj['area']:.0f} | Posisi={obj['center']}"
            )


def create_demo_image(path):
    img = np.full((500, 700, 3), 240, dtype=np.uint8)

    cv2.circle(img, (150, 150), 60, (255, 255, 255), -1)
    cv2.rectangle(img, (300, 100), (420, 220), (255, 255, 255), -1)

    pts = np.array([[550, 150], [500, 250], [600, 250]], np.int32)
    cv2.fillPoly(img, [pts], (255, 255, 255))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    detector = ObjectDetector()

    image_path = "../images/1.jpg"

    try:
        detector.load_image(image_path)

    except FileNotFoundError:
        demo_path = "../images/demo_objek.jpg"
        create_demo_image(demo_path)
        detector.load_image(demo_path)

    detector.preprocess()
    detector.detect_objects()
    detector.analyze()
    detector.draw_results()
    detector.show_results()
    detector.save_result()
    detector.generate_report()

    print("\nSelesai.")
