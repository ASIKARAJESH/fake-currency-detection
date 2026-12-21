
import os
import hashlib
import random
import shutil
from collections import defaultdict

SOURCE = "Indian Currency Dataset"
DESTINATION = "cleaned_dataset"

random.seed(42)

extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Collect unique images separately for each category
images = {
    "fake": {},
    "real": {}
}

for split in ["train", "test"]:
    for label in ["fake", "real"]:

        folder = os.path.join(SOURCE, split, label)

        if not os.path.isdir(folder):
            print("Missing folder:", folder)
            raise SystemExit

        for filename in os.listdir(folder):
            if filename.lower().endswith(extensions):

                path = os.path.join(folder, filename)

                with open(path, "rb") as f:
                    digest = hashlib.sha256(f.read()).hexdigest()

                # Keep only one copy of each exact image
                images[label][digest] = path

# Create a separate clean dataset
for split in ["train", "test"]:
    for label in ["fake", "real"]:
        os.makedirs(
            os.path.join(DESTINATION, split, label),
            exist_ok=True
        )

# Split unique images into 80% training and 20% testing
for label, unique_images in images.items():

    items = list(unique_images.items())
    random.shuffle(items)

    split_index = int(len(items) * 0.8)

    train_items = items[:split_index]
    test_items = items[split_index:]

    for split, selected in [
        ("train", train_items),
        ("test", test_items)
    ]:

        for digest, source_path in selected:

            extension = os.path.splitext(source_path)[1]

            new_name = digest[:12] + extension

            destination_path = os.path.join(
                DESTINATION, split, label, new_name
            )

            shutil.copy2(source_path, destination_path)

    print("\nCategory:", label)
    print("Unique images:", len(items))
    print("Training images:", len(train_items))
    print("Testing images:", len(test_items))

print("\n================================")
print("CLEAN DATASET CREATED SUCCESSFULLY!")
print("Original dataset was not modified.")
print("================================")
