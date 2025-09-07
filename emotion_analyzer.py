from transformers import pipeline
import re
from typing import List, Dict

class EmotionAnalyzer:
    def __init__(self, model_name: str = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"):
        """Initialize multilingual emotion analyzer"""
        self.model_name = model_name
        self.device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        
        print(f"😊 Loading emotion model: {model_name}")
        self.emotion_classifier = pipeline(
            "text-classification",
            model=model_name,
            device=0 if self.device == "cuda" else -1
        )
        print("✅ Emotion model loaded")
    
    def segment_text_for_emotion(self, word_segments: List[Dict], non_speech_events: List[Dict]) -> List[Dict]:
        """Segment text into emotion analysis units based on punctuation and pauses"""
        segments = []
        current_segment = []
        current_start = None
        current_end = None
        
        non_speech_events.sort(key=lambda x: x['start'])
        
        for i, word in enumerate(word_segments):
            word_text = word['word'].strip()
            
            if current_start is None:
                current_start = word['start']
            
            current_segment.append(word_text)
            current_end = word['end']
            
            # Check for sentence boundaries
            has_punctuation = any(p in word_text for p in ['.', '!', '?', ';', '。', '！', '？', '；'])
            
            # Check for significant pause
            has_pause = False
            if i < len(word_segments) - 1:
                next_word_start = word_segments[i + 1]['start']
                pause_duration = next_word_start - word['end']
                has_pause = pause_duration > 0.8
            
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
        try:
            # Clean text for emotion analysis
            clean_text = re.sub(r'\[.*?\]', '', text).strip()
            if not clean_text:
                return {'emotion': 'neutral', 'confidence': 0.5}
            
            result = self.emotion_classifier(clean_text)
            
            if isinstance(result, list) and len(result) > 0:
                top_result = result[0]
                # Map sentiment labels to emotions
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
    
    def process_emotion_analysis(self, word_segments: List[Dict], non_speech_events: List[Dict], language: str = "en") -> List[Dict]:
        """Process complete emotion analysis"""
        print("🔄 Segmenting text for emotion analysis...")
        emotion_segments = self.segment_text_for_emotion(word_segments, non_speech_events)
        
        print(f"🔄 Analyzing emotions in {language}...")
        for segment in emotion_segments:
            emotion_result = self.analyze_emotion(segment['text'], language)
            segment.update(emotion_result)
        
        return emotion_segments

    def main():
        # Example usage
        word_segments = [
            {'word': 'I', 'start': 0.0, 'end': 0.2},
            {'word': 'am', 'start': 0.2, 'end': 0.4},
            {'word': 'so', 'start': 0.4, 'end': 0.6},
            {'word': 'happy', 'start': 0.6, 'end': 1.0},
            {'word': '.', 'start': 1.0, 'end': 1.1},
            {'word': 'This', 'start': 2.0, 'end': 2.3},
            {'word': 'is', 'start': 2.3, 'end': 2.5},
            {'word': 'great', 'start': 2.5, 'end': 2.8},
            {'word': '!', 'start': 2.8, 'end': 2.9}
        ]
        
        non_speech_events = [
            {'type': 'laughter', 'start': 1.5, 'end': 1.8}
        ]
        
        analyzer = EmotionAnalyzer()
        results = analyzer.process_emotion_analysis(word_segments, non_speech_events, language="en")
        
        for res in results:
            print(res)
    
    if __name__ == "__main__":
        main()