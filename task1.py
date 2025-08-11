import tensorflow as tf

# Task 1: Print TensorFlow version
#print("TensorFlow version:", tf.__version__)


# Task 2: Create test_generator using test_datagen

from tensorflow.keras.preprocessing.image import ImageDataGenerator

img_rows, img_cols = 150, 150
batch_size = 32
n_epochs = 10
n_classes = 2
val_split = 0.2
verbosity = 1
path = 'o-vs-r-split/train/'
path_test = 'o-vs-r-split/test/'
input_shape = (img_rows, img_cols, 3)
labels = ['O', 'R']
seed = 42

# Create ImageDataGenerators for training and validation and testing
train_datagen = ImageDataGenerator(
    validation_split = val_split,
    rescale=1.0/255.0,
	width_shift_range=0.1, 
    height_shift_range=0.1, 
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    validation_split = val_split,
    rescale=1.0/255.0,
)

test_datagen = ImageDataGenerator(
    rescale=1.0/255.0
)

train_generator = train_datagen.flow_from_directory(
    directory = path,
    seed = seed,
    batch_size = batch_size, 
    class_mode='binary',
    shuffle = True,
    target_size=(img_rows, img_cols),
    subset = 'training'
)

val_generator = val_datagen.flow_from_directory(
    directory = path,
    seed = seed,
    batch_size = batch_size, 
    class_mode='binary',
    shuffle = True,
    target_size=(img_rows, img_cols),
    subset = 'validation'
)

print("Length of train_generator:", len(train_generator))



from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Model, Sequential
from tensorflow.keras.layers import Flatten, Dense, Dropout

# Input shape (150x150 RGB)
input_shape = (150, 150, 3)

# Step 1: Load VGG16 without top layer (pretrained on ImageNet)
vgg = VGG16(include_top=False, weights='imagenet', input_shape=input_shape)

# Step 2: Flatten the output of the last VGG layer
output = vgg.layers[-1].output
output = Flatten()(output)

# Step 3: Create a base model that includes VGG16 and the flatten layer
basemodel = Model(inputs=vgg.input, outputs=output)

# Step 4: Freeze all layers in the base model
# Step 4: Unfreeze only block5_conv3
set_trainable = False
for layer in basemodel.layers:
    if layer.name == 'block5_conv3':
        set_trainable = True
    layer.trainable = set_trainable

# Step 5: Build the final model
model = Sequential()
model.add(basemodel)
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(1, activation='sigmoid'))  # Binary classification

# Step 6: Print the model summary
#model.summary()




from tensorflow.keras import optimizers

# Compile the model
model.compile(
    loss='binary_crossentropy',
    optimizer=optimizers.RMSprop(learning_rate=1e-4),
    metrics=['accuracy']
)


import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, LearningRateScheduler

# Learning rate exponential decay function
def exp_decay(epoch):
    initial_lrate = 1e-4
    k = 0.1
    return initial_lrate * np.exp(-k * epoch)

# Custom loss callback
class LossHistory_(tf.keras.callbacks.Callback):
    def on_train_begin(self, logs={}):
        self.losses = []
        self.lr = []
        
    def on_epoch_end(self, epoch, logs={}):
        self.losses.append(logs.get('loss'))
        self.lr.append(exp_decay(epoch))
        print('lr:', exp_decay(epoch))

loss_history_ = LossHistory_()
lrate_ = LearningRateScheduler(exp_decay)

# Model checkpoint path
checkpoint_path = 'O_R_tlearn_fine_tune_vgg16.keras'

# Callbacks
keras_callbacks = [
    EarlyStopping(monitor='val_loss', patience=4, mode='min', min_delta=0.01),
    ModelCheckpoint(checkpoint_path, monitor='val_loss', save_best_only=True, mode='min')
]

callbacks_list_ = [loss_history_, lrate_] + keras_callbacks


fine_tune_model = model.fit(
    train_generator,
    steps_per_epoch=5,
    epochs=5,  # Shorten epochs
    callbacks=callbacks_list_,
    validation_data=val_generator,
    validation_steps=1,  # Reduce to speed up
    verbose=1
)

val_generator = train_datagen.flow_from_directory(
    directory='o-vs-r-split/train/',
    target_size=(img_rows, img_cols),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation',
    seed=seed
)

history = fine_tune_model




from tensorflow.keras.models import load_model
from pathlib import Path
from sklearn import metrics
import glob


extract_feat_model = load_model('O_R_tlearn_vgg16.keras')
fine_tune_model = load_model('O_R_tlearn_fine_tune_vgg16.keras')

# Path to test data
IMG_DIM = (150, 150)
test_files_O = glob.glob('./o-vs-r-split/test/O/*')
test_files_R = glob.glob('./o-vs-r-split/test/R/*')

test_files = test_files_O[:50] + test_files_R[:50]  # Limit to 100 for speed

# Load and resize images
test_imgs = [tf.keras.preprocessing.image.img_to_array(
                tf.keras.preprocessing.image.load_img(img, target_size=IMG_DIM)
             ) for img in test_files]
test_imgs = np.array(test_imgs)

# Normalize pixel values
test_imgs_scaled = test_imgs.astype('float32') / 255.0

# Get actual labels from folder names
test_labels = [Path(fn).parent.name for fn in test_files]

# Convert labels to numeric and back converters
class2num_lt = lambda l: [0 if x == 'O' else 1 for x in l]
num2class_lt = lambda l: ['O' if x < 0.5 else 'R' for x in l]

test_labels_enc = class2num_lt(test_labels)

predictions_fine_tune_model = fine_tune_model.predict(test_imgs_scaled, verbose=0)
predictions_fine_tune_model = num2class_lt(predictions_fine_tune_model)

def plot_image_with_title(image, model_name, actual_label, predicted_label):
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    plt.figure(figsize=(4, 4))
    plt.imshow(image)
    plt.title(f"Model: {model_name}\nActual: {actual_label} | Predicted: {predicted_label}")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

index_to_plot = 1


plot_image_with_title(
    image=test_imgs[index_to_plot],
    model_name='Fine-Tuned Model',
    actual_label=test_labels[index_to_plot],
    predicted_label=predictions_fine_tune_model[index_to_plot]
)

