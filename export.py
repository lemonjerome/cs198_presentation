from ultralytics import YOLO

# Download YOLOv8n-seg if not already cached
model = YOLO('yolov8n-seg.pt')

# Export to ONNX
model.export(format='onnx')
