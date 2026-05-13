import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np

def prepare_data(dataset_path, test_size=0.2, val_size=0.1):
    file_paths = []
    labels = []

    for emotion in os.listdir(dataset_path):
        emotion_folder = os.path.join(dataset_path, emotion)
        if os.path.isdir(emotion_folder):
            for file in os.listdir(emotion_folder):
                if file.endswith(".wav"):
                    file_paths.append(os.path.join(emotion_folder, file))
                    labels.append(emotion)

    le = LabelEncoder()
    encoded_labels = le.fit_transform(labels)

    # Train-Test split
    X_train, X_test, y_train, y_test = train_test_split(
        file_paths, encoded_labels,
        test_size=test_size,
        stratify=encoded_labels,
        random_state=42
    )

    # Train-Val split
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size=val_size,
        stratify=y_train,
        random_state=42
    )

    return X_train, X_val, X_test, y_train, y_val, y_test, le