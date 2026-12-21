import os
import cv2
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator

DATASET = "cleaned_dataset"
IMAGE_SIZE = 128

X_train = []
y_train = []
X_test = []
y_test = []

labels = {
    "fake": 0,
    "real": 1
}

for split in ["train", "test"]:

    for category, label in labels.items():

        folder = os.path.join(DATASET, split, category)

        for filename in os.listdir(folder):

            path = os.path.join(folder, filename)

            image = cv2.imread(path)

            if image is None:
                print("Could not read:", path)
                continue

            image = cv2.resize(
                image,
                (IMAGE_SIZE, IMAGE_SIZE)
            )

            image = image / 255.0

            if split == "train":
                X_train.append(image)
                y_train.append(label)
            else:
                X_test.append(image)
                y_test.append(label)

X_train = np.array(X_train, dtype=np.float32)
y_train = np.array(y_train)
X_test = np.array(X_test, dtype=np.float32)
y_test = np.array(y_test)

print("Original Training images:", len(X_train))
print("Testing images:", len(X_test))

# ---------- AUGMENT TRAINING DATA (8 extra copies per image) ----------
datagen = ImageDataGenerator(
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    fill_mode='nearest'
)

aug_X, aug_y = [], []
for img, label in zip(X_train, y_train):
    img_batch = img.reshape((1,) + img.shape)
    count = 0
    for batch in datagen.flow(img_batch, batch_size=1):
        aug_X.append(batch[0])
        aug_y.append(label)
        count += 1
        if count >= 8:
            break

X_train = np.concatenate([X_train, np.array(aug_X, dtype=np.float32)], axis=0)
y_train = np.concatenate([y_train, np.array(aug_y)], axis=0)
# ---------- END AUGMENT ----------

print("After augmentation -> Training images:", len(X_train))

np.savez(
    "preprocessed_data.npz",
    X_train=X_train,
    y_train=y_train,
    X_test=X_test,
    y_test=y_test
)

print("\nIMAGE PREPROCESSING COMPLETED!")
print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Image size:", IMAGE_SIZE, "x", IMAGE_SIZE)
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Saved as preprocessed_data.npz")