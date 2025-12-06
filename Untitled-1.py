# %%

import matplotlib.pyplot as plt  # For visualizing images and training history

# %%
# Batch size for training
BATCH_SIZE = 32

# Image dimensions (height and width)
IMAGE_SIZE = 256

# Number of image channels (e.g., 3 for RGB)
CHANNELS = 3

# Number of training epochs
EPOCHS = 50



# %%


# %%
# Load images from the "PlantVillage" directory as a TensorFlow dataset
# The images are shuffled, resized to (IMAGE_SIZE, IMAGE_SIZE), and batched according to BATCH_SIZE
import tensorflow as tf

dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "PlantVillage",
    seed=123,
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

# %%
class_names = dataset.class_names
class_names

# %%
# Take one batch of images and labels from the dataset
plt.figure(figsize=(10, 10))
for image_batch, label_batch in dataset.take(1):
    # Print the shape of the image batch (should be [BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE, CHANNELS])
    print(image_batch.shape)
    # Print the labels for this batch as numpy array
    print(label_batch.numpy())
    # Display the first 12 images in the batch
    for i in range(12):
        ax = plt.subplot(3, 4, i+1)  # Create a subplot in a 6x2 grid
        plt.imshow(image_batch[i].numpy().astype("uint8"))  # Show the image
        plt.title(class_names[label_batch[i]])  # Set the title as the class name
        plt.axis("off")  # Hide the axis for clarity

# %%
#train test split
# 80 % train
# 20 % test
# from 20 %test 10% validation 10% test
train_size = 0.8
len(dataset) * train_size
train_ds = dataset.take(54)
print("training dataset length",len(train_ds))

test_ds = dataset.skip(54)
print("test dataset length", len(test_ds))

val_size = 0.1
len(dataset) * val_size

val_ds=test_ds.take(6)
print("validation dataset length", len(val_ds))

test_ds=test_ds.skip(6)
print("test dataset length", len(test_ds))



# %%
# This function splits a TensorFlow dataset into train, validation, and test sets.
# It allows shuffling and custom split ratios.
def get_dataset_partitions_tf(ds, train_split=0.8, val_split=0.1, test_split=0.1, shuffle=True, shuffle_size=10000):
    assert (train_split + test_split + val_split) == 1

    ds_size = len(ds)

    if shuffle:
        ds = ds.shuffle(shuffle_size, seed=12)

    train_size = int(train_split * ds_size)
    val_size = int(val_split * ds_size)

    train_ds = ds.take(train_size)
    val_ds = ds.skip(train_size).take(val_size)
    test_ds = ds.skip(train_size).skip(val_size)

    return train_ds, val_ds, test_ds

# %%
train_ds,val_ds,test_ds  =get_dataset_partitions_tf(dataset)

# %%
len(train_ds)
len(val_ds)
len(test_ds)

# %%
# Cache the dataset in memory for faster access during training
# Shuffle the dataset with a buffer size of 1000 to randomize the order of examples
# Prefetch data for optimal GPU/CPU utilization (asynchronously prepares data while the model is training)
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)



# %%
for image_batch, label_batch in train_ds.take(1):
    print(image_batch[0].numpy())

# %%
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))])

# %%
#augmantation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.2),
])


# %% [markdown]
# 

# %%
input_size= (BATCH_SIZE,IMAGE_SIZE,IMAGE_SIZE,CHANNELS) 
n_classes = len(class_names)  # Set number of classes dynamically

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    data_augmentation,
    tf.keras.layers.Conv2D(32, kernel_size=(3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.MaxPooling2D((2,2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation='relu'),
    tf.keras.layers.Dense(n_classes, activation='softmax')
])

model.build(input_shape=(None, IMAGE_SIZE, IMAGE_SIZE, CHANNELS))  # Correct shape

# %%
models.summary() 

# %%
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)
history = model.fit(
    train_ds,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    validation_data=val_ds
)
loss = history.history['loss']
val_loss = history.history['val_loss']

# %%
plt.figure(figsize=(10, 10))
plt.subplot(1, 2, 1)
plt.plot(range(EPOCHS), acc, label='Training Accuracy')
plt.plot(range(EPOCHS), val_acc, label='Validation Accuracy')
plt.legend(loc='lower right')
plt.title('Training and Validation Metrics')

plt.subplot(1, 2, 2)
plt.plot(range(EPOCHS), loss, label='Training Loss')
plt.plot(range(EPOCHS), val_loss, label='Validation Loss')
plt.legend(loc='upper right')
plt.title('Training and Validation Loss')



# %%
import numpy as np
for images_batch, labels_batch in test_ds.take(1):
    first_image = images_batch[0].numpy().astype('uint8')
    first_label = labels_batch[0].numpy()

    print("first image to predict")
    plt.imshow(first_image)
    print("actual label:",class_names[first_label])

    batch_prediction = models.predict(images_batch)
    print("predicted label:",class_names[np.argmax(batch_prediction[0])])

# %%
    batch_prediction = model.predict(images_batch)
    print("predicted label:",class_names[np.argmax(batch_prediction[0])])
    img_array = tf.expand_dims(img_array, 0)  # Create a batch

    predictions = model.predict(img_array)

    predicted_class = class_names[np.argmax(predictions[0])]
    confidence = round(100 * (np.max(predictions[0])), 2)
    return predicted_class, confidence

# %%
plt.figure(figsize=(15, 15))
for images, labels in test_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))

        predicted_class, confidence = predict(models, images[i].numpy())
        actual_class = class_names[labels[i]]

        plt.title(f"Actual: {actual_class},\n Predicted: {predicted_class}.\n Confidence: {confidence}%")
        predicted_class, confidence = predict(model, images[i].numpy())
        actual_class = class_names[labels[i]]

        plt.title(f"Actual: {actual_class},\n Predicted: {predicted_class}.\n Confidence: {confidence}%")
        plt.axis("off")
# %%
import os

model_version = 2
save_dir = "Model"
os.makedirs(save_dir, exist_ok=True)
models.save(f"{save_dir}/{model_version}.h5")

# %%



