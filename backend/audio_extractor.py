# backend/audio_extractor.py
import os
import subprocess
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioExtractor:
    def __init__(self, output_dir="temp_audio"):
        """Initialize the audio extractor with an output directory."""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
    def extract_audio(self, video_path):
        """Extract audio from video file using subprocess to call ffmpeg directly.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Path to the extracted audio file
        """
        try:
            # Get the filename without extension
            base_name = os.path.basename(video_path).split('.')[0]
            audio_path = os.path.join(self.output_dir, f"{base_name}.wav")
            
            logger.info(f"Extracting audio from {video_path} to {audio_path}")
            
            # Extract audio using ffmpeg via subprocess
            # Format for Vosk: mono, 16-bit PCM WAV
            command = [
                'ffmpeg', '-i', video_path, 
                '-vn',                   # No video
                '-acodec', 'pcm_s16le',  # PCM 16-bit
                '-ac', '1',              # Mono
                '-ar', '16000',          # 16kHz sample rate
                '-y',                    # Overwrite output file
                audio_path
            ]
            
            subprocess.run(command, check=True, capture_output=True)
            
            logger.info(f"Audio extraction completed: {audio_path}")
            return audio_path
        
        except Exception as e:
            logger.error(f"Error extracting audio: {str(e)}")
            raise