import os
import cv2
from ultralytics import YOLO

# MODEL PATH
model = YOLO(r"C:\Users\Midhunraj N P\Documents\Underwater_AI_Project\notebooks\runs\detect\train3\weights\best.pt")

# FOLDERS
raw_folder = r"C:\Users\Midhunraj N P\Documents\Underwater_AI_Project\datasets\original_urpc\test\images"
enhanced_folder = r"C:\Users\Midhunraj N P\Documents\Underwater_AI_Project\results\ai_enhanced_dataset"

valid_ext = (".jpg", ".jpeg", ".png")

# GET FILES
raw_files = sorted([f for f in os.listdir(raw_folder) if f.lower().endswith(valid_ext)])
enhanced_files = sorted([f for f in os.listdir(enhanced_folder) if f.lower().endswith(valid_ext)])

# MATCH BY INDEX
limit = min(len(raw_files), len(enhanced_files))

raw_total = 0
enhanced_total = 0

for i in range(limit):

    raw_path = os.path.join(raw_folder, raw_files[i])
    enhanced_path = os.path.join(enhanced_folder, enhanced_files[i])

    raw_img = cv2.imread(raw_path)
    enhanced_img = cv2.imread(enhanced_path)

    if raw_img is None or enhanced_img is None:
        continue

    # DETECTION
    raw_results = model.predict(source=raw_img, verbose=False)
    enhanced_results = model.predict(source=enhanced_img, verbose=False)

    raw_count = len(raw_results[0].boxes)
    enhanced_count = len(enhanced_results[0].boxes)

    raw_total += raw_count
    enhanced_total += enhanced_count

# METRICS
improvement = ((enhanced_total - raw_total) / max(raw_total, 1)) * 100

print("\n====== FINAL RESULT ======")
print("Images Compared:", limit)
print("Raw Detections:", raw_total)
print("Enhanced Detections:", enhanced_total)
print(f"\n📈 Improvement: {improvement:.2f}%")

# DECISION
if improvement > 20:
    print("🚀 Significant Improvement")
elif improvement > 5:
    print("👍 Moderate Improvement")
elif improvement > 0:
    print("🙂 Slight Improvement")
else:
    print("⚠️ Needs Improvement")