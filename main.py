

import os
import glob
import time
import argparse

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from ultralytics import YOLO
from sklearn.metrics.pairwise import cosine_similarity


GOOD_DIR = "reference_good"
BAD_DIR = "reference_bad"          
APPLE_CLASS_ID = 47                
DETECTION_CONFIDENCE = 0.45        
KNN_K = 5                         

class FeatureExtractor:
   

    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        mobilenet = models.mobilenet_v2(
            weights=models.MobileNet_V2_Weights.IMAGENET1K_V1
        )

        self.model = nn.Sequential(
            mobilenet.features,              
            nn.AdaptiveAvgPool2d((1, 1)),     
            nn.Flatten(),
        )
        self.model = self.model.to(self.device)
        self.model.eval()  

        self.preprocess = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    def extract(self, image_bgr):
        
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        tensor = self.preprocess(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            features = self.model(tensor)

        features = features.squeeze().cpu().numpy()

        norm = np.linalg.norm(features)
        if norm > 0:
            features /= norm

        return features

    def extract_batch(self, images):

        if not images:
            return np.empty((0, 1280))

        tensors = []
        for img in images:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensors.append(self.preprocess(rgb))

        batch = torch.stack(tensors).to(self.device)

        with torch.no_grad():
            features = self.model(batch)

        features = features.cpu().numpy()

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return features / norms

def load_references(extractor):

    os.makedirs(GOOD_DIR, exist_ok=True)
    os.makedirs(BAD_DIR, exist_ok=True)

    def load_images(directory):
        paths = sorted(glob.glob(os.path.join(directory, "*.*")))
        images = []
        for p in paths:
            img = cv2.imread(p)
            if img is not None:
                images.append(img)
        return images

    good_imgs = load_images(GOOD_DIR)
    bad_imgs = load_images(BAD_DIR)

    print(f"[Эталоны] GOOD: {len(good_imgs)}, BAD: {len(bad_imgs)}")

    if not good_imgs or not bad_imgs:
        print(f"\n⚠️  Нужны эталоны в ОБЕИХ папках!")
        print(f"   Фото хороших яблок → {GOOD_DIR}/")
        print(f"   Фото плохих яблок  → {BAD_DIR}/")
        print(f"   Или запустите: python main.py --generate\n")
        return None, None

    print("   Извлечение признаков GOOD...")
    good_feat = extractor.extract_batch(good_imgs)

    print("   Извлечение признаков BAD...")
    bad_feat = extractor.extract_batch(bad_imgs)

    ref_features = np.vstack([good_feat, bad_feat])
    ref_labels = np.array([0] * len(good_feat) + [1] * len(bad_feat))

    return ref_features, ref_labels

def assess_quality(features, ref_features, ref_labels, k=KNN_K):

    sims = cosine_similarity(features.reshape(1, -1), ref_features)[0]

    k = min(k, len(sims))
    top_k = np.argsort(sims)[-k:]  

    good_weight = 0.0
    bad_weight = 0.0

    for idx in top_k:
        weight = max(0, sims[idx])  
        if ref_labels[idx] == 0:    
            good_weight += weight
        else:                        
            bad_weight += weight

    total = good_weight + bad_weight
    good_score = good_weight / total if total > 0 else 0.5

    label = "GOOD" if good_score > 0.5 else "BAD"
    return label, good_score


def generate_samples():
    os.makedirs(GOOD_DIR, exist_ok=True)
    os.makedirs(BAD_DIR, exist_ok=True)

    def draw_apple(size=250, color=(0, 0, 200), defects=0, seed=0):
        rng = np.random.RandomState(seed)
        img = np.ones((size, size, 3), dtype=np.uint8) * 230  

        center = size // 2
        radius = size // 3

        cv2.circle(img, (center, center), radius, color, -1)
        cv2.line(
            img,
            (center, center - radius),
            (center + 3, center - radius - 20),
            (30, 80, 50), 3
        )

        for _ in range(defects):
            angle = rng.uniform(0, 2 * np.pi)
            dist = rng.uniform(0.2, 0.7) * radius
            dx = int(center + dist * np.cos(angle))
            dy = int(center + dist * np.sin(angle))
            dr = rng.randint(8, 20)
            cv2.circle(img, (dx, dy), dr, (30, 50, 30), -1)

        return img
    good_colors = [
        (30, 30, 210),
        (20, 50, 230),   
        (40, 180, 60),   
        (30, 200, 80),   
        (50, 200, 230),  
        (20, 80, 220),   
        (40, 150, 190),  
        (35, 170, 70),   
        (25, 40, 200),   
        (30, 100, 200),  
    ]

    bad_colors = [
        (30, 30, 180),   (40, 80, 160),  (20, 60, 140),
        (50, 100, 130),  (30, 150, 50),  (25, 40, 170),
        (35, 70, 150),   (45, 90, 120),  (20, 50, 160),
        (40, 120, 60),
    ]

    for i, color in enumerate(good_colors):
        img = draw_apple(color=color, defects=0, seed=i)
        cv2.imwrite(os.path.join(GOOD_DIR, f"good_{i:02d}.jpg"), img)

    for i, color in enumerate(bad_colors):
        img = draw_apple(color=color, defects=3 + i % 4, seed=i + 100)
        cv2.imwrite(os.path.join(BAD_DIR, f"bad_{i:02d}.jpg"), img)

    print(f"✅ Создано 10 GOOD эталонов в {GOOD_DIR}/")
    print(f"✅ Создано 10 BAD эталонов в {BAD_DIR}/")

def main():
    parser = argparse.ArgumentParser(
        description="🍎 Система контроля качества яблок"
    )
    parser.add_argument(
        "--source", default="0",
        help="Источник видео: 0 = веб-камера, или путь к видеофайлу"
    )
    parser.add_argument(
        "--generate", action="store_true",
        help="Сгенерировать демо-эталоны перед запуском"
    )
    args = parser.parse_args()

    print()
    print("=" * 50)
    print("  🍎 Система контроля качества яблок")
    print("=" * 50)

    if args.generate:
        print()
        generate_samples()

    print()
    print("[1/3] Загрузка YOLOv8 (детекция яблок)...")
    yolo = YOLO("yolov8n.pt")

    print("[2/3] Загрузка MobileNetV2 (извлечение признаков)...")
    extractor = FeatureExtractor()
    print(f"       Устройство: {extractor.device}")

    print("[3/3] Загрузка эталонных изображений...")
    ref_features, ref_labels = load_references(extractor)
    has_refs = ref_features is not None

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"\n❌ Не удалось открыть источник: {source}")
        print("   Попробуйте: python main.py --source 0")
        print("   Или укажите путь к видеофайлу")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"\n🎬 Источник: {source} ({w}×{h})")
    print("   Q / ESC — выход")
    print("   S       — скриншот")
    print()

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()

        if not ret:
            if isinstance(source, str):
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            print("❌ Потеря видеопотока")
            break
        results = yolo(
            frame,
            conf=DETECTION_CONFIDENCE,
            classes=[APPLE_CLASS_ID],
            verbose=False,
        )

        n_apples = 0

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                det_conf = float(box.conf[0])
                h_frame, w_frame = frame.shape[:2]
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w_frame, x2)
                y2 = min(h_frame, y2)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                n_apples += 1
                if has_refs:
                    feat = extractor.extract(crop)
                    label, score = assess_quality(
                        feat, ref_features, ref_labels
                    )
                else:
                    label, score = "???", 0.5
                if label == "GOOD":
                    color = (0, 200, 0)     
                elif label == "BAD":
                    color = (0, 0, 220)     
                else:
                    color = (0, 200, 200)

                text = f"{label} ({score:.0%})"


                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                (tw, th), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
                )
                cv2.rectangle(
                    frame,
                    (x1, y1 - th - 10),
                    (x1 + tw + 10, y1),
                    color, -1
                )

                cv2.putText(
                    frame, text, (x1 + 5, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA
                )
        frame_count += 1
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0

        info_text = f"FPS: {fps:.1f} | Apples: {n_apples}"
        cv2.putText(
            frame, info_text, (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (0, 255, 255), 2, cv2.LINE_AA
        )

        if not has_refs:
            cv2.putText(
                frame,
                "NO REFERENCES! Run: python main.py --generate",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255), 2, cv2.LINE_AA
            )
        cv2.putText(
            frame,
            "Q/ESC: exit | S: screenshot",
            (10, frame.shape[0] - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (180, 180, 180), 1, cv2.LINE_AA
        )

        cv2.imshow("Apple Quality Control", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:    
            break
        elif key == ord('s'):
            cv2.imwrite("screenshot.jpg", frame)

        

    cap.release()
    cv2.destroyAllWindows()

    print()
    print("=" * 50)
    print(f"  ✅ Завершено. Обработано кадров: {frame_count}")
    print(f"     Средний FPS: {fps:.1f}")
    print("=" * 50)

if __name__ == "__main__":
    main()