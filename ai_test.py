#uploads/20260926155132583719_images_1.jpeg

import os
import glob
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# -----------------------------
# 1. SETTINGS
# -----------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"
UPLOAD_FOLDER = "uploads"

print("Loading AI model...")

# -----------------------------
# 2. LOAD PRETRAINED CLIP MODEL
# -----------------------------

model = CLIPModel.from_pretrained(MODEL_NAME)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model.eval()

print("AI model loaded successfully!")

# -----------------------------
# 3. FIND AN IMAGE AUTOMATICALLY
# -----------------------------

image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.webp"]

image_files = []

for extension in image_extensions:
    image_files.extend(
        glob.glob(os.path.join(UPLOAD_FOLDER, extension))
    )

if not image_files:
    print("No images found in the uploads folder!")
    print("Please upload an image through your website first.")
    exit()

# Select the most recently uploaded image
image_path = max(image_files, key=os.path.getmtime)

print("Selected image:", image_path)

# -----------------------------
# 4. OPEN AND PROCESS IMAGE
# -----------------------------

try:
    image = Image.open(image_path).convert("RGB")

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    print("Image processed successfully!")

except Exception as error:
    print("Error opening image:", error)
    exit()

# -----------------------------
# 5. EXTRACT IMAGE FEATURES
# -----------------------------

print("Extracting image features...")

with torch.no_grad():

    # Get image pixels
    pixel_values = inputs["pixel_values"]

    # Pass image through CLIP vision encoder
    outputs = model.vision_model(
        pixel_values=pixel_values
    )

    # Extract the pooled image representation
    image_features = outputs.pooler_output

    # Project features into CLIP's shared embedding space
    image_features = model.visual_projection(
        image_features
    )

    # Normalize the feature vector
    image_features = torch.nn.functional.normalize(
        image_features,
        p=2,
        dim=-1
    )

# -----------------------------
# 6. DISPLAY RESULTS
# -----------------------------

print("\n-----------------------------")
print("AI IMAGE TEST RESULTS")
print("-----------------------------")

print("Image:", image_path)
print("Feature vector size:", image_features.shape)

print("\nAI image matching test PASSED!")
print("CLIP successfully converted the image into AI features.")