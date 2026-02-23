import ssl
import whisper

ssl._create_default_https_context = ssl._create_unverified_context

def main():
    model = whisper.load_model("base")
    audio_file = 'audio_processing/Женщина произносит "Алло" (5 раз).mp3'
    result = model.transcribe(audio_file)
    print("Распознанный текст:", result['text'])

if __name__ == "__main__":
    main()