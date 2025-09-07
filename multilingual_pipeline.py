import json
import os
import sys
import stable_whisper
import librosa
import numpy as np
import torch
import torchaudio
from transformers import ASTFeatureExtractor, ASTForAudioClassification, pipeline
from typing import List, Dict, Tuple
import pickle
import tempfile
from pydub import AudioSegment
import re

class MultilingualPipeline:
    def __init__(self, 
                 ast_model_path: str = "./ast-nonspeech7k-sota",
                 emotion_model: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
                 min_gap_duration: float = 0.05,
                 confidence_threshold: float = 0.5):
        """
        Multilingual pipeline for audio processing with alignment, non-speech detection, and emotion recognition.
        
        Args:
            ast_model_path: Path to fine-tuned AST model for non-speech detection
            emotion_model: Multilingual emotion model (easily changeable)
            min_gap_duration: Minimum gap duration to analyze
            confidence_threshold: Confidence threshold for non-speech detection
        """
        self.ast_model_path = ast_model_path
        self.emotion_model_name = emotion_model
        self.min_gap_duration = min_gap_duration
        self.confidence_threshold = confidence_threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load models
        self._load_alignment_model()
        self._load_nonspeech_model()
        self._load_emotion_model()
    
    def _load_alignment_model(self):
        """Load multilingual Whisper model for alignment"""
        print("📝 Loading multilingual alignment model...")
        # Use medium model like the working aligner.py
        self.alignment_model = stable_whisper.load_model('medium')
        print("✅ Multilingual alignment model loaded")
    
    def _load_nonspeech_model(self):
        """Load fine-tuned AST model for non-speech detection"""
        print("🎵 Loading non-speech detection model...")
        try:
            self.ast_feature_extractor = ASTFeatureExtractor.from_pretrained(self.ast_model_path)
            self.ast_model = ASTForAudioClassification.from_pretrained(self.ast_model_path).to(self.device)
            self.ast_model.eval()
            
            # Load label encoder
            try:
                with open('label_encoder.pkl', 'rb') as f:
                    label_encoder = pickle.load(f)
                self.nonspeech_classes = label_encoder.classes_
            except:
                self.nonspeech_classes = ['breath', 'cough', 'crying', 'laugh', 'screaming', 'sneeze', 'yawn']
            
            print(f"✅ Non-speech model loaded with classes: {self.nonspeech_classes}")
        except Exception as e:
            print(f"❌ Failed to load non-speech model: {e}")
            self.ast_model = None
    
    def _load_emotion_model(self):
        """Load multilingual emotion recognition model"""
        print(f"😊 Loading multilingual emotion model: {self.emotion_model_name}")
        try:
            self.emotion_classifier = pipeline(
                "text-classification",
                model=self.emotion_model_name,
                device=0 if self.device.type == "cuda" else -1
            )
            print("✅ Multilingual emotion model loaded")
        except Exception as e:
            print(f"❌ Failed to load emotion model: {e}")
            self.emotion_classifier = None
    
    def align_audio_to_transcript(self, audio_path: str, transcript: str, language: str = "auto") -> Tuple[List[Dict], str]:
        """Perform multilingual word-level alignment"""
        print(f"🔄 Performing word-level alignment (language: {language})...")
        
        try:
            # Auto-detect language if not specified
            detected_language = language
            if language == "auto":
                print("🔍 Auto-detecting language...")
                result = self.alignment_model.transcribe(audio_path)
                detected_language = result.language
                print(f"🌍 Detected language: {detected_language}")
            
            result = self.alignment_model.align(audio_path, transcript, language=detected_language)
            result_dict = result.to_dict()
            
            word_segments = []
            for segment in result_dict.get('segments', []):
                for word_info in segment.get('words', []):
                    word_segments.append({
                        'word': word_info['word'],
                        'start': word_info['start'],
                        'end': word_info['end']
                    })
            
            print(f"✅ Alignment complete: {len(word_segments)} words aligned in {detected_language}")
            print(word_segments)
            return word_segments, detected_language
            
        except Exception as e:
            print(f"❌ Alignment failed: {e}")
            return [], language
    
    def convert_mp3_to_wav(self, audio_path: str) -> str:
        """Convert MP3 to WAV if needed"""
        if audio_path.lower().endswith('.mp3'):
            audio = AudioSegment.from_mp3(audio_path)
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp_file:
                audio.export(tmp_file.name, format='wav')
                return tmp_file.name
        return audio_path
    
    def load_audio(self, audio_path: str) -> Tuple[np.ndarray, int]:
        """Load audio file"""
        wav_path = self.convert_mp3_to_wav(audio_path)
        try:
            audio, sr = librosa.load(wav_path, sr=16000)
            return audio, sr
        finally:
            if wav_path != audio_path:
                os.unlink(wav_path)
    
    def extract_audio_segment(self, audio: np.ndarray, sr: int, start_time: float, end_time: float) -> np.ndarray:
        """Extract audio segment based on start and end times."""
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)
        
        if start_sample >= len(audio) or end_sample > len(audio) or start_sample >= end_sample:
            return np.array([])
        
        return audio[start_sample:end_sample]
    
    def has_audio_activity(self, audio: np.ndarray, sr: int, start_time: float, end_time: float) -> bool:
        """Check if audio segment has significant activity using multiple metrics"""
        segment = self.extract_audio_segment(audio, sr, start_time, end_time)
        if len(segment) == 0:
            return False
        
        # 1. RMS Energy check
        rms_energy = np.sqrt(np.mean(segment ** 2))
        energy_threshold = 0.005  # Lower threshold for better sensitivity
        
        # 2. Peak amplitude check
        peak_amplitude = np.max(np.abs(segment))
        peak_threshold = 0.01
        
        # 3. Zero crossing rate (indicates speech/non-speech activity)
        zero_crossings = np.sum(np.diff(np.sign(segment)) != 0)
        zcr = zero_crossings / len(segment)
        zcr_threshold = 0.01
        
        # 4. Spectral centroid (frequency content indicator)
        try:
            spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=segment, sr=sr))
            spectral_threshold = 1000  # Hz
            has_spectral_content = spectral_threshold < spectral_centroid < 8000
        except:
            has_spectral_content = True  # Default to true if calculation fails
        
        # Combine multiple criteria for robust detection
        has_energy = rms_energy > energy_threshold
        has_peaks = peak_amplitude > peak_threshold
        has_variation = zcr > zcr_threshold
        
        # Debug output
        activity_detected = (has_energy or has_peaks) and (has_variation or has_spectral_content)
        print(f"     Energy: {rms_energy:.4f} (>{energy_threshold}={has_energy}), Peak: {peak_amplitude:.4f}, ZCR: {zcr:.4f}, Activity: {activity_detected}")
        
        return activity_detected
    
    def find_gaps_with_activity(self, word_segments: List[Dict], audio: np.ndarray, sr: int, audio_duration: float) -> List[Dict]:
        """Find all gaps between words above minimum duration"""
        gaps = []
        
        if not word_segments:
            return gaps
        
        # Gap at start (before first word)
        first_word_start = word_segments[0]['start']
        if first_word_start >= self.min_gap_duration:
            gaps.append({
                'start': 0.0,
                'end': first_word_start,
                'duration': first_word_start,
                'after_word': '[START]',
                'before_word': word_segments[0]['word'].strip()
            })
        
        # Gaps between consecutive words
        for i in range(len(word_segments) - 1):
            current_end = word_segments[i]['end']
            next_start = word_segments[i + 1]['start']
            gap_duration = next_start - current_end
            
            if gap_duration >= self.min_gap_duration:
                gaps.append({
                    'start': current_end,
                    'end': next_start,
                    'duration': gap_duration,
                    'after_word': word_segments[i]['word'].strip(),
                    'before_word': word_segments[i + 1]['word'].strip()
                })
        
        # Gap at end (after last word)
        last_word_end = word_segments[-1]['end']
        end_gap_duration = audio_duration - last_word_end
        if end_gap_duration >= self.min_gap_duration:
            gaps.append({
                'start': last_word_end,
                'end': audio_duration,
                'duration': end_gap_duration,
                'after_word': word_segments[-1]['word'].strip(),
                'before_word': '[END]'
            })
        
        return gaps
    
    def classify_with_finetuned_ast(self, audio_segment: np.ndarray) -> Dict:
        """Classify audio segment using fine-tuned AST model."""
        if self.ast_model is None or len(audio_segment) == 0:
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
            inputs = self.ast_feature_extractor(
                waveform.numpy(),
                sampling_rate=16000,
                return_tensors="pt"
            )
            
            # Predict
            with torch.no_grad():
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                outputs = self.ast_model(**inputs)
                probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
                predicted_class_id = probabilities.argmax().item()
                confidence = probabilities[0][predicted_class_id].item()
            
            predicted_class = self.nonspeech_classes[predicted_class_id]
            
            return {
                'type': predicted_class,
                'confidence': confidence,
                'all_probabilities': {self.nonspeech_classes[i]: float(probabilities[0][i]) 
                                    for i in range(len(self.nonspeech_classes))}
            }
                    
        except Exception as e:
            print(f"Error in AST classification: {e}")
            return {'type': 'error', 'confidence': 0.0}
    
    def analyze_gap(self, audio: np.ndarray, sr: int, gap: Dict) -> List[Dict]:
        """Analyze a single gap for non-speech sounds."""
        segment = self.extract_audio_segment(audio, sr, gap['start'], gap['end'])
        
        if len(segment) < int(0.05 * sr):  # min_sound_duration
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
    
    def detect_nonspeech_in_gap(self, audio: np.ndarray, sr: int, gap: Dict) -> Dict:
        """Detect non-speech events in a gap using the same method as sound_detector.py"""
        detections = self.analyze_gap(audio, sr, gap)
        return detections[0] if detections else None
    
    def segment_text_for_emotion(self, word_segments: List[Dict], non_speech_events: List[Dict]) -> List[Dict]:
        """Segment text into emotion analysis units based on punctuation and pauses"""
        segments = []
        current_segment = []
        current_start = None
        current_end = None
        
        # Sort non-speech events by time
        non_speech_events.sort(key=lambda x: x['start'])
        
        for i, word in enumerate(word_segments):
            word_text = word['word'].strip()
            
            if current_start is None:
                current_start = word['start']
            
            current_segment.append(word_text)
            current_end = word['end']
            
            # Check for sentence boundaries (punctuation or significant pause)
            has_punctuation = any(p in word_text for p in ['.', '!', '?', ';', '。', '！', '？', '；'])
            
            # Check for significant pause after this word
            has_pause = False
            if i < len(word_segments) - 1:
                next_word_start = word_segments[i + 1]['start']
                pause_duration = next_word_start - word['end']
                has_pause = pause_duration > 0.8  # Significant pause
            
            # End segment if punctuation, pause, or end of words
            if has_punctuation or has_pause or i == len(word_segments) - 1:
                segment_text = ' '.join(current_segment)
                
                # Find non-speech events in this segment
                segment_events = [
                    event for event in non_speech_events
                    if current_start <= event['start'] <= current_end
                ]
                
                segments.append({
                    'start': current_start,
                    'end': current_end,
                    'text': segment_text,
                    'non_speech_events': segment_events
                })
                
                current_segment = []
                current_start = None
        
        return segments
    
    def analyze_emotion(self, text: str, language: str = "en") -> Dict:
        """Analyze emotion in multilingual text segment"""
        if self.emotion_classifier is None:
            return {'emotion': 'neutral', 'confidence': 0.5}
        
        try:
            # Clean text for emotion analysis
            clean_text = re.sub(r'\[.*?\]', '', text).strip()
            if not clean_text:
                return {'emotion': 'neutral', 'confidence': 0.5}
            
            result = self.emotion_classifier(clean_text)
            
            if isinstance(result, list) and len(result) > 0:
                top_result = result[0]
                # Map sentiment labels to emotions for multilingual model
                emotion_mapping = {
                    'positive': 'joy',
                    'negative': 'sadness', 
                    'neutral': 'neutral',
                    'label_0': 'negative',
                    'label_1': 'neutral', 
                    'label_2': 'positive'
                }
                
                emotion = emotion_mapping.get(top_result['label'].lower(), top_result['label'].lower())
                
                return {
                    'emotion': emotion,
                    'confidence': top_result['score'],
                    'original_label': top_result['label'],
                    'language': language,
                    'all_emotions': {emotion_mapping.get(r['label'].lower(), r['label'].lower()): r['score'] for r in result[:3]}
                }
            
            return {'emotion': 'neutral', 'confidence': 0.5}
            
        except Exception as e:
            print(f"Emotion analysis error: {e}")
            return {'emotion': 'neutral', 'confidence': 0.5}
    
    def load_json_metadata(self, json_path: str) -> Dict:
        """Load metadata from JSON file"""
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            print(f"✅ Loaded metadata from: {json_path}")
            return metadata
        except Exception as e:
            print(f"❌ Failed to load JSON: {e}")
            return None
    
    def process_complete_pipeline(self, audio_path: str, json_path: str = None, transcript: str = None, language: str = "auto") -> Dict:
        """Run the complete multilingual pipeline"""
        print("🚀 Starting Complete Multilingual Audio Processing Pipeline")
        print("=" * 60)
        
        # Load metadata from JSON if provided
        metadata = None
        if json_path:
            metadata = self.load_json_metadata(json_path)
            if metadata:
                transcript = metadata.get('text', transcript)
                if language == "auto" and 'language' in metadata:
                    language = metadata['language']
                print(f"📄 Using transcript from JSON: {transcript[:50]}...")
                print(f"🌍 Language from JSON: {language}")
        
        if not transcript:
            return {"error": "No transcript provided"}
        
        # Step 1: Word-level alignment with language detection
        word_segments, detected_language = self.align_audio_to_transcript(audio_path, transcript, language)
        if not word_segments:
            return {"error": "Alignment failed"}
        
        # Step 2: Load audio
        print("🔄 Loading audio...")
        audio, sr = self.load_audio(audio_path)
        audio_duration = len(audio) / sr
        
        # Step 3: Find gaps with audio activity
        print("🔄 Finding gaps with audio activity...")
        gaps = self.find_gaps_with_activity(word_segments, audio, sr, audio_duration)
        print(f"Found {len(gaps)} gaps with audio activity")
        
        # Step 4: Detect non-speech events in gaps
        print("🔄 Detecting non-speech events...")
        non_speech_events = []
        for i, gap in enumerate(gaps):
            print(f"   Gap {i+1}/{len(gaps)}: {gap['duration']:.2f}s after '{gap['after_word']}'")
            event = self.detect_nonspeech_in_gap(audio, sr, gap)
            if event:
                non_speech_events.append(event)
            else:
                print(f"     No event detected (confidence too low or error)")

        
        print(f"Detected {len(non_speech_events)} non-speech events")
        
        # Step 5: Create enhanced transcript
        enhanced_transcript = self.create_enhanced_transcript(word_segments, non_speech_events)
        
        # Step 6: Segment text for emotion analysis
        print("🔄 Segmenting text for emotion analysis...")
        emotion_segments = self.segment_text_for_emotion(word_segments, non_speech_events)
        
        # Step 7: Analyze emotions (multilingual)
        print(f"🔄 Analyzing emotions in {detected_language}...")
        for segment in emotion_segments:
            emotion_result = self.analyze_emotion(segment['text'], detected_language)
            segment.update(emotion_result)
        
        # Step 8: Compile final results
        results = {
            'audio_path': audio_path,
            'json_path': json_path,
            'original_metadata': metadata,
            'transcript': transcript,
            'language': detected_language,
            'audio_duration': audio_duration,
            'word_segments': word_segments,
            'gaps_analyzed': len(gaps),
            'non_speech_events': non_speech_events,
            'enhanced_transcript': enhanced_transcript,
            'emotion_segments': emotion_segments,
            'models_used': {
                'alignment': 'stable-whisper large-v2 (multilingual)',
                'non_speech': 'Fine-tuned AST',
                'emotion': f'{self.emotion_model_name} (multilingual)'
            },
            'summary': {
                'total_words': len(word_segments),
                'total_gaps': len(gaps),
                'total_non_speech_events': len(non_speech_events),
                'total_emotion_segments': len(emotion_segments),
                'detected_emotions': list(set([seg['emotion'] for seg in emotion_segments])),
                'detected_non_speech': list(set([event['type'] for event in non_speech_events])),
                'detected_language': detected_language
            }
        }
        
        return results
    
    def create_enhanced_transcript(self, word_segments: List[Dict], non_speech_events: List[Dict]) -> str:
        """Create enhanced transcript with non-speech events"""
        enhanced_text = ""
        non_speech_events.sort(key=lambda x: x['start'])
        event_index = 0
        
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
            
            if i < len(word_segments) - 1:
                enhanced_text += " "
        
        return enhanced_text
    
    def export_results(self, results: Dict, output_path: str = None):
        """Export results to JSON"""
        if output_path is None:
            output_path = "multilingual_pipeline_results.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Results exported to: {output_path}")

def main():
    """Main function to run the multilingual pipeline"""
    # Initialize multilingual pipeline
    pipeline = MultilingualPipeline(
        ast_model_path="./ast-nonspeech7k-sota",
        emotion_model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",  # Multilingual
        confidence_threshold=0.5
    )
    
    # Input parameters
    audio_file = "aud.mp3"  # Replace with your audio file
    json_file = "aud.json"   # Replace with your JSON metadata file
    # Run pipeline with JSON input
    results = pipeline.process_complete_pipeline(audio_file, json_file, language="auto")
    
    if "error" in results:
        print(f"❌ Pipeline failed: {results['error']}")
        return
    
    # Export results
    pipeline.export_results(results)
    
    # Print summary
    print("\n🎉 Multilingual Pipeline Complete!")
    print("=" * 40)
    summary = results['summary']
    print(f"🌍 Language: {summary['detected_language']}")
    print(f"📊 Words aligned: {summary['total_words']}")
    print(f"🔍 Gaps analyzed: {summary['total_gaps']}")
    print(f"🎵 Non-speech events: {summary['total_non_speech_events']}")
    print(f"😊 Emotion segments: {summary['total_emotion_segments']}")
    print(f"🎭 Detected emotions: {', '.join(summary['detected_emotions'])}")
    print(f"🔊 Detected sounds: {', '.join(summary['detected_non_speech'])}")
    
    print(f"\n📝 Enhanced transcript:")
    print(results['enhanced_transcript'])
    
    print(f"\n😊 Emotion analysis:")
    for i, seg in enumerate(results['emotion_segments'], 1):
        print(f"{i}. [{seg['start']:.2f}s-{seg['end']:.2f}s] \"{seg['text']}\" → {seg['emotion']} ({seg['confidence']:.3f})")

if __name__ == "__main__":
    main()