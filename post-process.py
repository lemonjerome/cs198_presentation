import cv2               # OpenCV for image reading, drawing, and visualization
import numpy as np       # NumPy for array and matrix operations
import torch             # PyTorch for model device management
from ultralytics import YOLO  # Ultralytics library for YOLO models
import random            # Used to generate random but consistent colors for labels

# ==============================
#        CONFIGURATION
# ==============================
MODEL_PATH  = "yolo11x-seg.pt"     # Path to your YOLOv11 segmentation model (.pt file) - download from https://docs.ultralytics.com/tasks/segment/#models
IMAGE_PATH  = "gta.jpg"            # Path to the input image
OUTPUT_PATH = "segmented_output.jpg"  # Path where the annotated image will be saved
CONF_THRES  = 0.5                  # Minimum confidence to consider a detection valid (0.0-1.0)
ALPHA       = 0.45                 # Transparency for mask overlays (0 = transparent, 1 = solid)
SHOW_WINDOW = True                 # Set to False to skip showing a pop-up window

# ==============================
#        LOAD MODEL
# ==============================
# Detect if the Mac GPU (Metal Performance Shaders - MPS) is available, else fallback to CPU.
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Loading model on device: {device}")

# Load the YOLO model (from Ultralytics)
# YOLO() class automatically handles loading weights, architecture, and metadata
model = YOLO(MODEL_PATH)

# Run inference on the input image.
# Key parameters:
# - conf: confidence threshold for filtering out weak detections
# - imgsz: input image size for the network (default 640x640)
# - device: device to run the model (CPU, CUDA, or MPS)
# - verbose: disables console logging for cleaner output
results = model(IMAGE_PATH, conf=CONF_THRES, imgsz=640, device=device, verbose=False)
res = results[0]  # Take the first (and only) image result in the batch

# ==============================
#        LOAD IMAGE
# ==============================
# Load the original image for drawing boxes and masks
img = cv2.imread(IMAGE_PATH)
if img is None:
    raise FileNotFoundError(f"Image not found: {IMAGE_PATH}")
H, W = img.shape[:2]  # Image height and width
out = img.copy()      # Make a copy of the original for visualization

# ==============================
#        SETUP COLORS & LABELS
# ==============================
# Get class name mapping (class_id -> class_name)
# res.names is a dictionary provided by the model
names = res.names if hasattr(res, "names") else model.names

# Use deterministic random colors for each class
random.seed(0)
palette = {
    cid: (random.randint(0, 255), random.randint(0, 255), random.randint(0, 255))
    for cid in names.keys()
}

# ==============================
#        CHECK FOR DETECTIONS
# ==============================
# If no objects detected, save the original image and exit
if res.boxes is None or len(res.boxes) == 0:
    cv2.imwrite(OUTPUT_PATH, img)
    print(f"No objects found. Saved original image to {OUTPUT_PATH}")
    raise SystemExit

# ==============================
#        DRAW DETECTIONS
# ==============================
# Check if segmentation masks exist (YOLOv11-seg supports instance segmentation)
masks_tensor = getattr(res, "masks", None)
has_masks = masks_tensor is not None and masks_tensor.data is not None

# Loop through each detected object
for i in range(len(res.boxes)):
    # Extract bounding box coordinates (x1, y1, x2, y2)
    box = res.boxes[i]
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

    # Get class ID and detection confidence
    cls_id = int(box.cls[0].item())     # Class ID (e.g., 0=person, 1=car, etc.)
    conf   = float(box.conf[0].item())  # Confidence score (0.0-1.0)

    # Assign a color based on class ID
    color = palette.get(cls_id, (0, 255, 0))
    label = f"{names.get(cls_id, cls_id)} {conf:.2f}"

    # ----- Draw Bounding Box -----
    # Rectangle for bounding box
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    # Draw background rectangle for label
    (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(out, (x1, y1 - th - 6), (x1 + tw + 2, y1), color, -1)

    # Write label text
    cv2.putText(out, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ----- Draw Segmentation Mask -----
    if has_masks and i < res.masks.data.shape[0]:
        # Extract binary mask for the instance
        m = res.masks.data[i].cpu().numpy()  # Convert tensor -> numpy array

        # Resize mask to match the original image size
        if m.shape[0] != H or m.shape[1] != W:
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

        # Convert mask to binary (threshold at 0.5)
        bin_mask = (m > 0.5).astype(np.uint8)

        # Create a colored overlay for the mask region
        colored = np.zeros_like(out, dtype=np.uint8)
        colored[bin_mask == 1] = color

        # Blend the mask with the original image using transparency
        out = cv2.addWeighted(out, 1.0, colored, ALPHA, 0)

        # Optionally, draw contours around the segmented object
        cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, color, 2)

# ==============================
#        SAVE & SHOW
# ==============================
# Save the final annotated image to disk
cv2.imwrite(OUTPUT_PATH, out)
print(f"Saved visualization to {OUTPUT_PATH}")

# Display in a GUI window (press any key to close)
if SHOW_WINDOW:
    cv2.imshow("YOLOv11 Segmentation", out)
    print("Press any key in the window to close…")
    cv2.waitKey(0)
    cv2.destroyAllWindows()