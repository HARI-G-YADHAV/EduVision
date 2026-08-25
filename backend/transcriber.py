# backend/transcriber.py
import os
import logging
from vosk import Model, KaldiRecognizer, SetLogLevel
import wave
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VoskTranscriber:
    """Transcribe audio using Vosk offline speech recognition."""
    
    def __init__(self, model_path=None):
        """Initialize the Vosk transcriber with a model path."""
        SetLogLevel(-1)  # Reduce Vosk logging
        
        # Default model location if not specified
        if model_path is None:
            # Check if the default model directory exists
            default_model_path = "models/vosk-model-small-en-us-0.15"
            if not os.path.exists(default_model_path):
                raise ValueError(
                    f"Vosk model not found at {default_model_path}. "
                    "Please download a model from https://alphacephei.com/vosk/models"
                )
            model_path = default_model_path
        
        logger.info(f"Loading Vosk model from {model_path}")
        self.model = Model(model_path)
        
    def transcribe(self, audio_path):
        """Transcribe audio file to text using Vosk.
        
        Args:
            audio_path: Path to the audio file (should be WAV format)
            
        Returns:
            Transcribed text
        """
        try:
            logger.info(f"Transcribing audio: {audio_path}")
            
            # Open the audio file
            wf = wave.open(audio_path, "rb")
            
            # Check if the audio format is compatible with Vosk
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
                logger.error("Audio file must be WAV format mono PCM.")
                raise ValueError("Audio file must be WAV format mono PCM.")
            
            # Create recognizer with the model
            rec = KaldiRecognizer(self.model, wf.getframerate())
            rec.SetWords(True)
            
            # Process audio chunks
            results = []
            while True:
                data = wf.readframes(4000)
                if len(data) == 0:
                    break
                if rec.AcceptWaveform(data):
                    part_result = json.loads(rec.Result())
                    if "text" in part_result:
                        results.append(part_result["text"])
            
            # Get the final chunk
            part_result = json.loads(rec.FinalResult())
            if "text" in part_result:
                results.append(part_result["text"])
            
            # Combine all parts
            transcription = " ".join(results)
            logger.info(f"Transcription completed: {len(transcription)} characters")
            return transcription
            
        except Exception as e:
            logger.error(f"Error transcribing with Vosk: {str(e)}")
            raise

