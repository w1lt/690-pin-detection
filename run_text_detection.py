import os
from text_detection import extract_ic_text


input_folder = "text_images"

for filename in os.listdir(input_folder):
    if filename.lower().endswith((".png", ".jpg", ".jpeg")):
        print("\n-----", filename, "-----")
        text = extract_ic_text(os.path.join(input_folder, filename))
        print("\nExtracted text:")
        for t in text:
            print(" ", t)
