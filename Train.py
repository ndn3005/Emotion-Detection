import tensorflow as tf
import os
import matplotlib.pyplot as plt
import numpy as np

# Đường dẫn dữ liệu
train_dir = r"data/train"
val_dir = r"data/val"

IMG_SIZE = (48, 48)
BATCH_SIZE = 64

# Lấy class từ thư mục con
class_names = sorted(os.listdir(train_dir))
num_classes = len(class_names)
print("Classes:", class_names)

# Dataset từ file path
train_files = tf.data.Dataset.list_files(train_dir + "/*/*", shuffle=True)
val_files = tf.data.Dataset.list_files(val_dir + "/*/*", shuffle=True)


# Gán nhãn từ tên thư mục
def get_label(file_path):
    parts = tf.strings.split(file_path, os.sep)
    label = parts[-2]
    label_id = tf.argmax(tf.cast(class_names == label, tf.int32))
    return label_id


# Tiền xử lý ảnh Grayscale
def decode_img(file_path):
    label = get_label(file_path)
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=1)  # Chuyển ảnh về Grayscale
    img = tf.image.resize(img, IMG_SIZE)
    img = img / 255.0
    return img, label


# Augmentation nâng cao
def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, max_delta=0.2)
    img = tf.image.random_contrast(img, lower=0.6, upper=1.4)
    return img, label


# Pipeline train/val
train_ds = (
    train_files
    .map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    .map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    .shuffle(1000)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

val_ds = (
    val_files
    .map(decode_img, num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)


# ================== Mô hình CNN mới ==================
def create_cnn_model():
    model = tf.keras.models.Sequential([
        tf.keras.layers.Conv2D(32, (3, 3), padding='same', activation='relu', input_shape=(48, 48, 1)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Conv2D(64, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Conv2D(128, (3, 3), padding='same', activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Dropout(0.25),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])

    return model


model = create_cnn_model()
model.summary()

# Thay đổi Learning Rate cho Optimizer để hội tụ tốt hơn
optimizer = tf.keras.optimizers.Adam(learning_rate=0.0005)
model.compile(optimizer=optimizer,
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

# ================== Callback tối ưu ==================
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=0.00001)
]

# ================== Train ==================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=60   ,
    callbacks=callbacks
)

# ================== Lưu model dạng .h5 ==================
model.save("emotion_detection1.h5")
print("✅ Model đã lưu: emotion_detection1.h5")

# ================== Biểu đồ huấn luyện ==================
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Accuracy qua các epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Loss qua các epoch')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show()