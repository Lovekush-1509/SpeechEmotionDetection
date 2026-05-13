import sys
from utils import prepare_data
from inference import predict_emotion


audio_path = ''
if len(sys.argv) >= 2:
    audio_path = sys.argv[1]
else:
    audio_path = input("Enter audio file path: ")
    audio_path = sys.argv[0]

# Load label encoder
_, _, _, _, _, _, label_encoder = prepare_data("dataset")

model_path = "best_model.pth"
emotion, probs = predict_emotion(audio_path,model_path,label_encoder)

print("\nPredicted Emotion:", emotion)
print("Probability Scores:", probs)

# python predict.py tests/happy.wav