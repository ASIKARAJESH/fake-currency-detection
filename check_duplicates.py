
import os
import hashlib
from collections import defaultdict

DATASET_PATH = "Indian Currency Dataset"

folders = [
    os.path.join(DATASET_PATH, "train", "fake"),
    os.path.join(DATASET_PATH, "train", "real"),
    os.path.join(DATASET_PATH, "test", "fake"),
    os.path.join(DATASET_PATH, "test", "real")
]

image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

hash_groups = defaultdict(list)

for folder in folders:
    if not os.path.isdir(folder):
        print("Folder not found:", folder)
        continue

    for filename in os.listdir(folder):
        if filename.lower().endswith(image_extensions):
            path = os.path.join(folder, filename)

            with open(path, "rb") as file:
                image_hash = hashlib.sha256(file.read()).hexdigest()

            hash_groups[image_hash].append(path)

print("\n========== DATASET REPORT ==========")

total = sum(len(paths) for paths in hash_groups.values())
unique = len(hash_groups)
duplicate_files = total - unique

print("Total images:", total)
print("Unique images:", unique)
print("Duplicate copies:", duplicate_files)

print("\nDuplicate image groups:")

for paths in hash_groups.values():
    if len(paths) > 1:
        print("\nRepeated image:")
        for path in paths:
            print(" -", path)

print("\nDuplicate checking completed!")
