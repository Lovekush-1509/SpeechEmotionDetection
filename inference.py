import torch
import numpy as np
from dataset import SERDataset
from model import SER_CNN
import librosa
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def predict_emotion(audio_path, model_path, label_encoder):
    model = SER_CNN(num_classes=len(label_encoder.classes_))
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()

    # Same preprocessing as dataset
    signal, sr = librosa.load(audio_path, sr=22050)
    samples = 22050 * 3

    if len(signal) > samples:
        signal = signal[:samples]
    else:
        signal = np.pad(signal, (0, samples - len(signal)))

    mel_spec = librosa.feature.melspectrogram(y=signal, sr=22050, n_mels=128)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec_db = (mel_spec_db - mel_spec_db.min()) / (
        mel_spec_db.max() - mel_spec_db.min() + 1e-6
    )

    img = Image.fromarray(mel_spec_db).resize((128, 128))
    spec = np.expand_dims(np.array(img), axis=0)
    spec = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    img.show() #showing image

    with torch.no_grad():
        outputs = model(spec)
        probs = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()

    emotion = label_encoder.inverse_transform([predicted_class])[0]
    probabilities = probs.cpu().numpy()[0]

    return emotion, probabilities