import os
import glob
import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

# -----------------------------
# SETTINGS
# -----------------------------

MODEL_NAME = "openai/clip-vit-base-patch32"
UPLOAD_FOLDER = "uploads"

# -----------------------------
# LOAD CLIP
# -----------------------------

print("Loading AI model...")

model = CLIPModel.from_pretrained(MODEL_NAME)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)

model.eval()

print("AI model loaded successfully!")

# -----------------------------
# FIND IMAGES
# -----------------------------

image_extensions = ["*.jpg", "*.jpeg", "*.png", "*.webp"]

image_files = []

for extension in image_extensions:
    image_files.extend(
        glob.glob(os.path.join(UPLOAD_FOLDER, extension))
    )

# Need at least 2 images
if len(image_files) < 2:
    print("\nERROR: At least 2 images are required.")
    print("Put two images inside the uploads folder.")
    exit()

# Sort by modification time
image_files.sort(key=os.path.getmtime)

# Use the two most recently uploaded images
image1_path = image_files[-2]
image2_path = image_files[-1]

print("\nImage 1:", image1_path)
print("Image 2:", image2_path)

# -----------------------------
# OPEN IMAGES
# -----------------------------

image1 = Image.open(image1_path).convert("RGB")
image2 = Image.open(image2_path).convert("RGB")

# -----------------------------
# PROCESS IMAGES
# -----------------------------

inputs1 = processor(
    images=image1,
    return_tensors="pt"
)

inputs2 = processor(
    images=image2,
    return_tensors="pt"
)

# -----------------------------
# EXTRACT FEATURES
# -----------------------------

print("\nExtracting image features...")

with torch.no_grad():

    output1 = model.vision_model(
        pixel_values=inputs1["pixel_values"]
    )

    output2 = model.vision_model(
        pixel_values=inputs2["pixel_values"]
    )

    features1 = model.visual_projection(
        output1.pooler_output
    )

    features2 = model.visual_projection(
        output2.pooler_output
    )

# Normalize
features1 = torch.nn.functional.normalize(
    features1,
    p=2,
    dim=-1
)

features2 = torch.nn.functional.normalize(
    features2,
    p=2,
    dim=-1
)

# -----------------------------
# CALCULATE SIMILARITY
# -----------------------------

similarity = torch.matmul(
    features1,
    features2.T
).item()

# Convert to percentage
similarity_percentage = similarity * 100

# -----------------------------
# RESULT
# -----------------------------

print("\n==============================")
print("AI IMAGE SIMILARITY RESULT")
print("==============================")

print(f"\nImage 1: {os.path.basename(image1_path)}")
print(f"Image 2: {os.path.basename(image2_path)}")

print(f"\nSimilarity score: {similarity_percentage:.2f}%")

if similarity_percentage >= 80:
    print("Result: Very visually similar")

elif similarity_percentage >= 60:
    print("Result: Visually similar")

elif similarity_percentage >= 40:
    print("Result: Some visual similarity")

else:
    print("Result: Low visual similarity")

print("\nAI image comparison test completed!")