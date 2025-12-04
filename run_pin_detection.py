import os
from pin_detection import detect_pins

input_folder = "defect_images"
output_folder = "output_pins"

os.makedirs(output_folder, exist_ok=True)

for filename in os.listdir(input_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        in_path = os.path.join(input_folder, filename)
        out_path = os.path.join(output_folder, "pins_" + filename)
        print(f"\n=== Processing: {filename} ===")
        detect_pins(in_path, out_path)
