import cv2
import numpy as np
import os

# =========================
# 🔧 Konfigurasi model YOLOv3
# =========================
CFG_PATH = "yolov3-tiny.cfg"           # file cfg hasil training
WEIGHTS_PATH = "yolov3.weights"   # file weights hasil training
CLASSES_PATH = "_classes.txt"          # file class names (1 per baris)
CONF_THRESHOLD = 0.2                   # batas minimum confidence
NMS_THRESHOLD = 0.3                    # non-max suppression

# =========================
# 📄 Load class names
# =========================
if not os.path.exists(CLASSES_PATH):
    raise FileNotFoundError(f"[ERROR] File class tidak ditemukan: {CLASSES_PATH}")

with open(CLASSES_PATH, "r") as f:
    classes = [line.strip() for line in f.readlines()]

# =========================
# 🧠 Load YOLO model
# =========================
if not os.path.exists(CFG_PATH) or not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError("[ERROR] File cfg atau weights tidak ditemukan!")

net = cv2.dnn.readNetFromDarknet(CFG_PATH, WEIGHTS_PATH)
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# =========================
# 🔍 Fungsi deteksi objek
# =========================
def detect_objects(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"[ERROR] Tidak bisa membaca gambar: {image_path}")
        return

    height, width, _ = img.shape

    # Preprocessing
    blob = cv2.dnn.blobFromImage(img, 1 / 255.0, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    class_ids, confidences, boxes = [], [], []

    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > CONF_THRESHOLD:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    indexes = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)

    if len(indexes) == 0:
        print("[INFO] Tidak ada objek terdeteksi pada gambar ini.")
    else:
        print(f"[INFO] {len(indexes)} objek terdeteksi pada gambar: {image_path}")

    for i in indexes.flatten():
        x, y, w, h = boxes[i]
        label = str(classes[class_ids[i]])
        confidence = confidences[i]
        color = (0, 255, 0)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        cv2.putText(img, f"{label} ({confidence:.2f})", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imshow("Garbage Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# =========================
# 🚀 Bagian utama program
# =========================
if __name__ == "__main__":
    IMAGE_INPUT = "sampah.jpg"  # bisa juga folder berisi gambar

    if os.path.isdir(IMAGE_INPUT):
        for file in os.listdir(IMAGE_INPUT):
            if file.endswith(".jpg") or file.endswith(".png"):
                detect_objects(os.path.join(IMAGE_INPUT, file))
    else:
        detect_objects(IMAGE_INPUT)
