import json
import librosa
import numpy as np
import torch
import torchaudio
from transformers import ASTFeatureExtractor, ASTForAudioClassification
from typing import List, Dict, Tuple
import pickle
import os
import tempfile
from pydub import AudioSegment

class FinetunedNonSpeechDetector:
    def __init__(self, 
                 model_path: str = "./ast-nonspeech7k-sota",
                 min_gap_duration: float = 0.1,
                 min_sound_duration: float = 0.05,
                 confidence_threshold: float = 0.5):
        """
        Initialize fine-tuned AST non-speech sound detector.
        
        Args:
            model_path: Path to fine-tuned AST model
            min_gap_duration: Minimum duration (seconds) of gap between words to analyze
            min_sound_duration: Minimum duration (seconds) for a non-speech sound to be reported
            confidence_threshold: Minimum confidence score for sound classification
        """
        self.model_path = model_path
        self.min_gap_duration = min_gap_duration
        self.min_sound_duration = min_sound_duration
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load fine-tuned model
        self.model, self.feature_extractor, self.classes = self._load_finetuned_model()
    
    def _load_finetuned_model(self):
        """Load fine-tuned AST model."""
        print(f"Loading fine-tuned AST model from {self.model_path}...")
        
        try:
            # Load model and feature extractor
            feature_extractor = ASTFeatureExtractor.from_pretrained(self.model_path)
            model = ASTForAudioClassification.from_pretrained(self.model_path).to(self.device)
            model.eval()
            
            # Load label encoder
            try:
                with open('label_encoder.pkl', 'rb') as f:
                    label_encoder = pickle.load(f)
                classes = label_encoder.classes_
            except:
                classes = ['breath', 'cough', 'crying', 'laugh', 'screaming', 'sneeze', 'yawn']
            
            print(f"✅ Fine-tuned AST model loaded successfully with {len(classes)} classes: {classes}")
            return model, feature_extractor, classes
            
        except Exception as e:
            print(f"❌ Failed to load fine-tuned model: {e}")
            return None, None, []
    
    def convert_mp3_to_wav(self, audio_path: str) -> str:
        """Convert MP3 to WAV if needed"""
        if audio_path.lower().endswith('.mp3'):
            audio = AudioSegment.from_mp3(audio_path)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                audio.export(tmp_file.name, format='wav')
                return tmp_file.name
        return audio_path
    
    def load_audio(self, audio_path: str, target_sr: int = 16000) -> Tuple[np.ndarray, int]:
        """Load MP3 audio file for processing."""
        try:
            print(f"Loading audio from: {audio_path}")
            wav_path = self.convert_mp3_to_wav(audio_path)
            
            try:
                audio, sr = librosa.load(wav_path, sr=target_sr)
                print(f"✅ Audio loaded: {len(audio)/sr:.2f}s duration, {sr}Hz sample rate")
                return audio, sr
            finally:
                if wav_path != audio_path:
                    os.unlink(wav_path)
                    
        except Exception as e:
            print(f"❌ Error loading audio: {e}")
            return None, None
    
    def load_transcript(self, json_path: str) -> Dict:
        """Load transcript JSON from file."""
        try:
            print(f"Loading transcript from: {json_path}")
            with open(json_path, 'r', encoding='utf-8') as f:
                transcript_json = json.load(f)
            
            # Validate required fields
            required_fields = ['word_segments', 'duration']
            for field in required_fields:
                if field not in transcript_json:
                    raise ValueError(f"Missing required field: {field}")
            
            print(f"✅ Transcript loaded: {len(transcript_json['word_segments'])} word segments")
            return transcript_json
            
        except FileNotFoundError:
            print(f"❌ JSON file not found: {json_path}")
            return None
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON format: {e}")
            return None
        except Exception as e:
            print(f"❌ Error loading transcript: {e}")
            return None
    
    def has_audio_activity(self, audio: np.ndarray, sr: int, start_time: float, end_time: float) -> bool:
        """Check if audio segment has significant activity using energy threshold"""
        segment = self.extract_audio_segment(audio, sr, start_time, end_time)
        if len(segment) == 0:
            return False
        
        # Calculate RMS energy
        rms_energy = np.sqrt(np.mean(segment ** 2))
        energy_threshold = 0.01  # Adjust based on your audio
        
        return rms_energy > energy_threshold
    
    def find_gaps_between_words(self, word_segments: List[Dict], audio: np.ndarray = None, sr: int = None, audio_duration: float = None) -> List[Dict]:
        """Find gaps between words where non-speech sounds might occur, including start/end gaps with audio activity."""
        gaps = []
        
        if not word_segments:
            return gaps
        
        # Check gap at start (before first word) if audio provided
        if audio is not None and sr is not None:
            first_word_start = word_segments[0]['start']
            if first_word_start >= self.min_gap_duration:
                if self.has_audio_activity(audio, sr, 0.0, first_word_start):
                    gaps.append({
                        'start': 0.0,
                        'end': first_word_start,
                        'duration': first_word_start,
                        'after_word': '[START]',
                        'before_word': word_segments[0]['word'].strip()
                    })
        
        # Find gaps between consecutive words
        for i in range(len(word_segments) - 1):
            current_end = word_segments[i]['end']
            next_start = word_segments[i + 1]['start']
            
            gap_duration = next_start - current_end
            
            if gap_duration >= self.min_gap_duration:
                # Check if gap has audio activity (if audio provided)
                if audio is not None and sr is not None:
                    if self.has_audio_activity(audio, sr, current_end, next_start):
                        gaps.append({
                            'start': current_end,
                            'end': next_start,
                            'duration': gap_duration,
                            'after_word': word_segments[i]['word'].strip(),
                            'before_word': word_segments[i + 1]['word'].strip()
                        })
                else:
                    # If no audio provided, include all gaps (backward compatibility)
                    gaps.append({
                        'start': current_end,
                        'end': next_start,
                        'duration': gap_duration,
                        'after_word': word_segments[i]['word'].strip(),
                        'before_word': word_segments[i + 1]['word'].strip()
                    })
        
        # Check gap at end (after last word) if audio provided
        if audio is not None and sr is not None and audio_duration is not None:
            last_word_end = word_segments[-1]['end']
            end_gap_duration = audio_duration - last_word_end
            
            if end_gap_duration >= self.min_gap_duration:
                if self.has_audio_activity(audio, sr, last_word_end, audio_duration):
                    gaps.append({
                        'start': last_word_end,
                        'end': audio_duration,
                        'duration': end_gap_duration,
                        'after_word': word_segments[-1]['word'].strip(),
                        'before_word': '[END]'
                    })
        
        return gaps
    
    def extract_audio_segment(self, audio: np.ndarray, sr: int, 
                             start_time: float, end_time: float) -> np.ndarray:
        """Extract audio segment based on start and end times."""
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        if start_sample >= len(audio) or end_sample > len(audio) or start_sample >= end_sample:
            return np.array([])
        
        return audio[start_sample:end_sample]
    
    def classify_with_finetuned_ast(self, audio_segment: np.ndarray) -> Dict:
        """
        Classify audio segment using fine-tuned AST model.
        
        Args:
            audio_segment: Audio data (16kHz)
            
        Returns:
            Classification results with confidence scores
        """
        if self.model is None or len(audio_segment) == 0:
            return {'type': 'silence', 'confidence': 0.0}
        
        try:
            # Convert to torch tensor
            waveform = torch.from_numpy(audio_segment).float()
            
            # Pad or crop to model's expected length (10 seconds)
            target_length = 160000
            current_length = len(waveform)
            
            if current_length < target_length:
                padding = target_length - current_length
                waveform = torch.nn.functional.pad(waveform, (0, padding))
            else:
                waveform = waveform[:target_length]
            
            # Extract features
            inputs = self.feature_extractor(
                waveform.numpy(),
                sampling_rate=16000,
                return_tensors="pt"
            )
            
            # Predict
            with torch.no_grad():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = probabilities.argmax().item()
                confidence = probabilities[0][predicted_class_id].item()
            
            predicted_class = self.classes[predicted_class_id]
            
            return {
                'type': predicted_class,
                'confidence': confidence,
                'all_probabilities': {self.classes[i]: float(probabilities[0][i]) 
                                    for i in range(len(self.classes))}
            }
                    
        except Exception as e:
            print(f"Error in AST classification: {e}")
            return {'type': 'error', 'confidence': 0.0}
    
    def analyze_gap(self, audio: np.ndarray, sr: int, gap: Dict) -> List[Dict]:
        """Analyze a single gap for non-speech sounds."""
        segment = self.extract_audio_segment(audio, sr, gap['start'], gap['end'])
        
        if len(segment) < int(self.min_sound_duration * sr):
            return []
        
        classification = self.classify_with_finetuned_ast(segment)
        
        if (classification['confidence'] >= self.confidence_threshold and 
            classification['type'] not in ['silence', 'error']):
            
            return [{
                'start': gap['start'],
                'end': gap['end'],
                'duration': gap['duration'],
                'type': classification['type'],
                'confidence': classification['confidence'],
                'after_word': gap['after_word'],
                'before_word': gap['before_word'],
                'all_probabilities': classification.get('all_probabilities', {})
            }]
        
        return []
    
    def process_files(self, audio_path: str, json_path: str) -> Dict:
        """
        Process audio and transcript files to detect non-speech sounds.
        
        Args:
            audio_path: Path to MP3 audio file
            json_path: Path to JSON transcript file
            
        Returns:
            Dictionary containing detection results
        """
        if self.model is None:
            return {"error": "Fine-tuned model not loaded"}
        
        # Load files
        transcript_json = self.load_transcript(json_path)
        if transcript_json is None:
            return {"error": "Failed to load transcript JSON"}
        
        audio, sr = self.load_audio(audio_path)
        if audio is None:
            return {"error": "Failed to load MP3 audio"}
        
        # Find gaps and analyze (with audio activity detection)
        audio_duration = len(audio) / sr
        gaps = self.find_gaps_between_words(transcript_json['word_segments'], audio, sr, audio_duration)
        print(f"🔍 Analyzing {len(gaps)} gaps (including start/end with audio activity)...")
        
        non_speech_events = []
        
        for i, gap in enumerate(gaps):
            print(f"   Gap {i+1}/{len(gaps)}: {gap['duration']:.2f}s after '{gap['after_word']}'")
            
            detections = self.analyze_gap(audio, sr, gap)
            non_speech_events.extend(detections)
        
        # Create enhanced transcript
        enhanced_transcript = self.create_enhanced_transcript(transcript_json, non_speech_events)
        
        return {
            'original_transcript': transcript_json,
            'non_speech_events': non_speech_events,
            'enhanced_transcript': enhanced_transcript,
            'summary': {
                'total_non_speech_events': len(non_speech_events),
                'total_gaps_analyzed': len(gaps),
                'audio_duration': transcript_json['duration'],
                'model_used': 'Fine-tuned AST',
                'event_types': list(set([event['type'] for event in non_speech_events])),
                'available_classes': list(self.classes)
            }
        }
    
    def create_enhanced_transcript(self, transcript_json: Dict, non_speech_events: List[Dict]) -> str:
        """Create enhanced transcript with non-speech sounds inserted."""
        word_segments = transcript_json['word_segments']
        enhanced_text = ""
        
        non_speech_events.sort(key=lambda x: x['start'])
        event_index = 0
        
        # Process words and inter-word events
        for i, word_segment in enumerate(word_segments):
            enhanced_text += word_segment['word']
            
            word_end = word_segment['end']
            next_word_start = word_segments[i + 1]['start'] if i + 1 < len(word_segments) else float('inf')
            
            # Add non-speech events between words
            while (event_index < len(non_speech_events) and 
                   non_speech_events[event_index]['start'] >= word_end and
                   non_speech_events[event_index]['start'] < next_word_start):
                
                event = non_speech_events[event_index]
                enhanced_text += f" [{event['type'].upper()}:{event['confidence']:.2f}]"
                event_index += 1
            
            # Add space after word if not the last word
            if i < len(word_segments) - 1:
                enhanced_text += " "
        
        return enhanced_text
    
    def export_results(self, results: Dict, output_path: str = None):
        """Export results to JSON file."""
        if output_path is None:
            output_path = f"finetuned_results_{results['original_transcript'].get('id', 'audio')}.json"
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"✅ Results exported to {output_path}")
        except Exception as e:
            print(f"❌ Error exporting results: {e}")

def process_with_finetuned(audio_path: str, json_path: str):
    """
    Process audio and transcript files using fine-tuned AST model.
    
    Args:
        audio_path: Path to MP3 audio file
        json_path: Path to JSON transcript file
    """
    print("🎵 Fine-tuned AST Non-Speech Sound Detector")
    print("=" * 50)
    
    # Initialize detector
    detector = FinetunedNonSpeechDetector(
        model_path="./ast-nonspeech7k-sota",
        min_gap_duration=0.1,
        min_sound_duration=0.05,
        confidence_threshold=0.5
    )
    
    if detector.model is None:
        print("❌ Cannot proceed without fine-tuned model")
        return
    
    # Process files
    results = detector.process_files(audio_path, json_path)
    
    if "error" in results:
        print(f"❌ Error: {results['error']}")
        return
    
    # Export results
    detector.export_results(results)
    
    # Print results
    print(f"\n🎯 Enhanced Transcript:")
    print("=" * 60)
    print(results['enhanced_transcript'])
    
    summary = results['summary']
    print(f"\n📊 Detection Summary:")
    print("=" * 30)
    print(f"• Non-speech events found: {summary['total_non_speech_events']}")
    print(f"• Gaps analyzed: {summary['total_gaps_analyzed']}")
    print(f"• Audio duration: {summary['audio_duration']:.2f}s")
    print(f"• Model used: {summary['model_used']}")
    print(f"• Available classes: {', '.join(summary['available_classes'])}")
    
    if summary['event_types']:
        print(f"• Event types detected: {', '.join(summary['event_types'])}")
    
    # Print detailed events
    if results['non_speech_events']:
        print(f"\n🔍 Detailed Non-Speech Events:")
        print("=" * 50)
        for i, event in enumerate(results['non_speech_events'], 1):
            print(f"{i:2d}. {event['start']:6.2f}s-{event['end']:6.2f}s | "
                  f"{event['type']:15s} | Confidence: {event['confidence']:.3f}")
            print(f"     Context: After '{event['after_word']}' → Before '{event['before_word']}'")
            
            # Show top 3 probabilities
            if 'all_probabilities' in event:
                probs = event['all_probabilities']
                sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
                prob_str = ", ".join([f"{cls}:{prob:.3f}" for cls, prob in sorted_probs])
                print(f"     Top predictions: {prob_str}")

if __name__ == "__main__":
    # Update these paths with your actual files
    audio_file = "aud.mp3"      # Replace with your MP3 file
    json_file = "output/aud_aligned.json" # Replace with your JSON file
    
    print("🔄 Running Gap-based Analysis with Fine-tuned Model...")
    process_with_finetuned(audio_file, json_file)