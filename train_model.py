import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, Input, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

data = np.load("preprocessed_data.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test,  y_test  = data["X_test"],  data["y_test"]

print("X_train:", X_train.shape, "X_test:", X_test.shape)
print("Class counts train:", np.bincount(y_train.astype(int)))

if X_train.max() > 1.0:
    X_train = X_train.astype("float32") / 255.0
    X_test  = X_test.astype("float32") / 255.0

if X_train.ndim == 3:
    X_train = np.expand_dims(X_train, -1)
    X_test  = np.expand_dims(X_test, -1)

H, W, C = X_train.shape[1], X_train.shape[2], X_train.shape[3]

classes = np.unique(y_train.astype(int))
weights = compute_class_weight('balanced', classes=classes, y=y_train.astype(int))
class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
print("Class weights:", class_weight)

model = Sequential([
    Input(shape=(H, W, C)),
    Conv2D(32, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

os.makedirs("model", exist_ok=True)
callbacks = [
    EarlyStopping(monitor='val_loss', patience=7, restore_best_weights=True),
    ModelCheckpoint("model/currency_model.h5", monitor='val_accuracy', save_best_only=True, verbose=1)
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=30,
    batch_size=16,
    class_weight=class_weight,
    callbacks=callbacks,
    verbose=1
)

model.save("model/currency_model.h5")
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print("Model saved to model/currency_model.h5")
print(f"Test Loss: {loss:.4f} | Test Accuracy: {acc*100:.2f}%")