# Create your views here.
from django.shortcuts import render, HttpResponse
from django.contrib import messages
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.conf import settings


# Create your views here.
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

from django.shortcuts import render

def training(request):
    import tensorflow as tf
    import numpy as np
    import matplotlib.pyplot as plt
    import pandas as pd
    from pathlib import Path
    from sklearn.model_selection import train_test_split
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    AK = Path(r"C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset\Ak")
    Ala_Idris = Path(r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset\Ala_Idris')
    Buzgulu = Path(r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset\Buzgulu')
    Dimnit = Path(r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset\Dimnit')
    Nazli = Path(r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset\Nazli')

    def get_image_paths():
        grape_varieties = {
            'ak': AK,
            'ala_idris': Ala_Idris,
            'buzgulu': Buzgulu,
            'dimnit': Dimnit,
            'nazli': Nazli
        }

        image_paths = {}
        for variety, path in grape_varieties.items():
            image_paths[variety] = list(path.glob('*.png'))

        return image_paths

    image_paths = get_image_paths()

    Dataset = pd.DataFrame(columns=['image_path', 'label'])
    Dataset['image_path'] = image_paths['ak'] + image_paths['ala_idris'] + image_paths['buzgulu'] + image_paths['dimnit'] + image_paths['nazli']
    Dataset['label'] = ['ak']*len(image_paths['ak']) + ['ala_idris']*len(image_paths['ala_idris']) + ['buzgulu']*len(image_paths['buzgulu']) + ['dimnit']*len(image_paths['dimnit']) + ['nazli']*len(image_paths['nazli'])

    Dataset = Dataset.sample(frac=1).reset_index(drop=True)
    train_Data, test_Data = train_test_split(Dataset, test_size=0.2, random_state=42)

    seed = 123  
    train_data = tf.keras.utils.image_dataset_from_directory(
        r"C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset",
        labels='inferred',
        label_mode='categorical',
        image_size=(256, 256),
        batch_size=32,
        validation_split=0.2,
        subset='training',
        seed=seed
    )

    validation_data = tf.keras.utils.image_dataset_from_directory(
        r"C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\media\Grapevine_Leaves_Image_Dataset",
        labels='inferred',
        label_mode='categorical',
        image_size=(256, 256),
        batch_size=32,
        validation_split=0.2,
        subset='validation',
        seed=seed
    )

    train_data = train_data.map(lambda x, y: (x / 255.0, y))
    validation_data = validation_data.map(lambda x, y: (x / 255.0, y))

    base_model  = tf.keras.applications.DenseNet121(
        weights='imagenet',
        include_top = False,
        input_shape=(256,256,3),
        pooling='avg'
    )

    base_model.trainable = False
    model = tf.keras.Sequential([
        base_model,
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(120, activation='relu'),
        tf.keras.layers.Dense(5, activation='softmax')
    ])

    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    history = model.fit(
        train_data,
        validation_data=validation_data,
        epochs=30
    )

    model.save('Grape_rafi.h5')

    accuracy = history.history['accuracy']
    val_accuracy = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']

    return render(request, 'users/training_grape.html', {
        'accuracy': accuracy,
        'val_accuracy': val_accuracy,
        'loss': loss,
        'val_loss': val_loss
    })

import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from django.shortcuts import render
from pathlib import Path
import h5py
import json
import shutil

# Paths for model files
MODEL_PATH = r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\Grape_rafi.h5'
FIXED_MODEL_PATH = r'C:\Users\anuku\OneDrive\Desktop\Grape_vine_leaf_images\Grape_rafi_fixed.h5'
_model = None

def repair_h5_model(src, dst):
    """Copy HDF5 file and replace any layer `name` values containing '/' with '_' in model_config."""
    shutil.copy2(src, dst)
    with h5py.File(dst, 'r+') as f:
        model_config = f.attrs.get('model_config')
        if model_config is None:
            return False
        if isinstance(model_config, bytes):
            model_config = model_config.decode('utf-8')
        config = json.loads(model_config)

        def replace_names(obj):
            if isinstance(obj, dict):
                for k, v in list(obj.items()):
                    if k == 'name' and isinstance(v, str) and '/' in v:
                        obj[k] = v.replace('/', '_')
                    else:
                        replace_names(v)
            elif isinstance(obj, list):
                for item in obj:
                    replace_names(item)

        replace_names(config)
        f.attrs['model_config'] = json.dumps(config).encode('utf-8')
    return True


def get_model():
    """Lazily load (and repair if needed) the Keras model."""
    global _model
    if _model is None:
        try:
            _model = tf.keras.models.load_model(MODEL_PATH)
        except Exception as e:
            # Try repairing model file if deserialization fails due to invalid names
            if 'character `/`' in str(e) or 'could not be deserialized' in str(e) or 'cannot contain character `/`' in str(e):
                repaired = repair_h5_model(MODEL_PATH, FIXED_MODEL_PATH)
                if repaired:
                    _model = tf.keras.models.load_model(FIXED_MODEL_PATH)
                else:
                    raise e
            else:
                raise e
    return _model

# Define class labels
class_labels = ['ak', 'ala_idris', 'buzgulu', 'dimnit', 'nazli']

def predict_image(request):
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']

        # Ensure 'temp/' directory exists
        temp_dir = 'temp/'
        os.makedirs(temp_dir, exist_ok=True)

        img_path = os.path.join(temp_dir, img_file.name)

        # Save the uploaded image temporarily
        with open(img_path, 'wb') as f:
            for chunk in img_file.chunks():
                f.write(chunk)

        # Load and preprocess the image
        img = image.load_img(img_path, target_size=(256, 256))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
        img_array = img_array / 255.0  # Normalize

        # Make prediction
        model = get_model()
        predictions = model.predict(img_array)
        predicted_class = class_labels[np.argmax(predictions)]  # Get class name
        confidence = np.max(predictions) * 100  # Get confidence percentage

        return render(request, 'users/predict_grape.html', {
            'predicted_class': predicted_class,
            'confidence': confidence
        })

    return render(request, 'users/predict_grape.html')


