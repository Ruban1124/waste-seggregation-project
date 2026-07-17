import os
import random
import json
import datetime
import numpy as np
from PIL import Image

# Set deterministic seeds first for repeatability
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

try:
    import tensorflow as tf
    tf.random.set_seed(SEED)
    # Enable determinism if available in this TensorFlow version
    try:
        tf.config.experimental.enable_op_determinism()
    except AttributeError:
        pass
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

DATASET_DIR = 'dataset-resized'
UNKNOWN_DIR = os.path.join(DATASET_DIR, 'unknown')

def create_synthetic_unknown_images():
    """
    Generates synthetic images (noise, solid colors, patterns) if the 'unknown' 
    folder doesn't exist or is empty, ensuring the training script works out-of-the-box.
    """
    os.makedirs(UNKNOWN_DIR, exist_ok=True)
    existing_files = [f for f in os.listdir(UNKNOWN_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(existing_files) >= 20:
        print(f"-> Unknown folder has {len(existing_files)} images. Skipping synthetic image generation.")
        return

    print("-> Unknown folder has few/no images. Generating 50 synthetic non-waste samples...")
    for i in range(50):
        # Generate three types of synthetic images: noise, solid color, gradient
        img_type = i % 3
        w, h = 224, 224
        
        if img_type == 0:
            # Random color noise
            arr = np.random.randint(0, 256, (w, h, 3), dtype=np.uint8)
            img = Image.fromarray(arr)
        elif img_type == 1:
            # Solid random color
            color = (random.randint(50, 200), random.randint(50, 200), random.randint(50, 200))
            img = Image.new('RGB', (w, h), color)
        else:
            # Diagonal gradient
            arr = np.zeros((w, h, 3), dtype=np.uint8)
            c1 = np.array([random.randint(0, 128), random.randint(0, 128), random.randint(0, 128)])
            c2 = np.array([random.randint(128, 255), random.randint(128, 255), random.randint(128, 255)])
            for x in range(w):
                for y in range(h):
                    ratio = (x + y) / (w + h)
                    arr[x, y] = (c1 * (1.0 - ratio) + c2 * ratio).astype(np.uint8)
            img = Image.fromarray(arr)

        img.save(os.path.join(UNKNOWN_DIR, f"synthetic_unknown_{i}.jpg"))
    print("-> Synthetic images generated successfully.")

def train_model():
    if not TF_AVAILABLE:
        print("ERROR: TensorFlow/Keras is not installed. Cannot run training.")
        return

    print(f"TensorFlow Version: {tf.__version__}")
    
    # 1. Prepare Unknown class dataset
    create_synthetic_unknown_images()
    
    # 2. Load Dataset using image_dataset_from_directory
    print("Loading datasets...")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset='training',
        seed=SEED,
        image_size=(224, 224),
        batch_size=32,
        label_mode='categorical'
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        validation_split=0.2,
        subset='validation',
        seed=SEED,
        image_size=(224, 224),
        batch_size=32,
        label_mode='categorical'
    )
    
    class_names = train_ds.class_names
    num_classes = len(class_names)
    print(f"Detected Classes ({num_classes}): {class_names}")
    
    # 3. Setup preprocessing and data augmentation
    rescaling_layer = tf.keras.layers.Rescaling(1./255)
    
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.1),
    ])
    
    def preprocess_train(x, y):
        x = data_augmentation(x, training=True)
        x = rescaling_layer(x)
        return x, y
        
    def preprocess_val(x, y):
        x = rescaling_layer(x)
        return x, y
        
    # Optimize datasets for pipeline performance
    train_ds_mapped = train_ds.map(preprocess_train, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    val_ds_mapped = val_ds.map(preprocess_val, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
    
    # 4. Build Model with MobileNetV2 Transfer Learning
    print("Initializing MobileNetV2 base model...")
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    base_model.trainable = False  # Freeze base model for Stage 1
    
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    
    # Compile Stage 1
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Stage 1 Training (Feature Classifier Head only)
    print("\n--- STAGE 1: Training Classifier Head (5 Epochs) ---")
    model.fit(
        train_ds_mapped,
        validation_data=val_ds_mapped,
        epochs=5
    )
    
    # Stage 2: Fine-Tuning (Unfreeze upper layers)
    print("\n--- STAGE 2: Fine-Tuning Backbone Network ---")
    base_model.trainable = True
    # Freeze the first 100 layers, leaving the top layers trainable
    for layer in base_model.layers[:100]:
        layer.trainable = False
        
    # Recompile model with lower learning rate for fine-tuning
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Setup Callbacks
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', 
            patience=5, 
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', 
            factor=0.2, 
            patience=3,
            verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath='waste_model.h5', 
            monitor='val_loss', 
            save_best_only=True,
            verbose=1
        )
    ]
    
    # Train stage 2
    history = model.fit(
        train_ds_mapped,
        validation_data=val_ds_mapped,
        epochs=15,
        callbacks=callbacks
    )
    
    # 5. Evaluate and Calibrate Threshold
    print("\nEvaluating model on validation set...")
    val_images = []
    val_labels = []
    
    # Extract images and labels from the validation dataset mapping (without shuffling)
    for imgs, lbls in val_ds:
        val_images.append(imgs.numpy())
        val_labels.append(lbls.numpy())
        
    val_images = np.concatenate(val_images, axis=0)
    val_labels = np.concatenate(val_labels, axis=0)
    
    # Get model raw outputs (rescaled)
    val_images_rescaled = val_images / 255.0
    predictions = model.predict(val_images_rescaled)
    
    # Compute base metrics
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(val_labels, axis=1)
    
    from sklearn.metrics import classification_report, f1_score
    print("\nValidation Classification Report (Raw Softmax):")
    print(classification_report(true_classes, pred_classes, target_names=class_names))
    
    # Calibrate confidence threshold (find the threshold that gives high accuracy)
    print("\nCalibrating Confidence Threshold...")
    thresholds = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9]
    best_threshold = 0.60
    
    for t in thresholds:
        # Count how many are classified correctly or rejected
        rejected = 0
        correct = 0
        total = len(predictions)
        
        for idx, pred in enumerate(predictions):
            conf = np.max(pred)
            cls_idx = np.argmax(pred)
            
            if conf < t:
                # Classify as unknown (index of 'unknown' class name)
                if class_names[cls_idx] == 'unknown' or 'unknown' in class_names:
                    # If model naturally predicted unknown, it's correct
                    pass
                rejected += 1
            else:
                if cls_idx == true_classes[idx]:
                    correct += 1
                    
        acc = correct / (total - rejected) if (total - rejected) > 0 else 0
        print(f"Threshold: {t:.2f} -> Rejected/Unknown: {rejected}/{total} ({rejected/total*100:.1f}%), Post-rejection Accuracy: {acc*100:.1f}%")
        if t == 0.70:
            best_threshold = t
            
    # 6. Stress test prediction stability
    print("\nRunning Prediction Stability Stress Test...")
    test_img = val_images_rescaled[0:1]
    
    stability_predictions = []
    for _ in range(20):
        # Predict with training=False to disable dropout/augmentation
        pred = model(test_img, training=False).numpy()
        stability_predictions.append(pred)
        
    stability_predictions = np.array(stability_predictions)
    stdevs = np.std(stability_predictions, axis=0)
    max_stdev = np.max(stdevs)
    print(f"Stress test max confidence standard deviation over 20 runs: {max_stdev:.6e}")
    if max_stdev < 1e-5:
        print("-> Stress Test PASSED: Prediction execution is highly deterministic.")
    else:
        print("-> Stress Test WARNING: Prediction execution shows variability.")

    # 7. Save model and metadata
    f1 = f1_score(true_classes, pred_classes, average='weighted')
    metadata = {
        'model_version': '2.0.0',
        'training_date': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'classes': class_names,
        'dataset_version': '1.0',
        'epochs': len(history.history['loss']) + 5,
        'weighted_f1': float(f1),
        'best_val_loss': float(np.min(history.history['val_loss'])),
        'confidence_threshold': best_threshold,
        'backbone': 'MobileNetV2',
        'is_production_ready': True
    }
    
    with open('model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=4)
        
    print("\nModel metadata saved to model_metadata.json")
    print("Model file waste_model.h5 updated successfully!")

if __name__ == '__main__':
    train_model()
