from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import os
import threading
import queue
import io
import logging
import pyaudio
import speech_recognition as sr
import time
from faster_whisper import WhisperModel
import requests

app = Flask(__name__)
CORS(app)

# 사용자 데이터 파일
USERS_FILE = 'users.json'

def load_users():
    """파일에서 사용자 데이터 로드"""
    if os.path.exists(USERS_FILE):
        try:
            with open(USERS_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except:
            pass
    return {
        'admin': 'password123',
        'test': 'test123'
    }

def save_users(users):
    """사용자 데이터를 파일에 저장"""
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

# 사용자 데이터 로드
USERS = load_users()

# STT 상태 관리
stt_state = {
    'is_listening': False,
    'is_paused': False,
    'last_transcription': '',
    'stt_instance': None
}

def ask_local_ai(prompt):
    """규칙 기반 AI - 설치 없이 바로 사용 가능"""
    prompt_lower = prompt.lower().strip()
    
    # 키워드 기반 응답
    responses = {
        # 인사
        '안녕': '안녕하세요! 무엇을 도와드릴까요?',
        '안녕하세요': '안녕하세요! 무엇을 도와드릴까요?',
        '하이': '안녕! 뭐 필요해?',
        
        # 감사
        '감사': '천만에요! 필요하신 것이 있으면 언제든지 말씀해주세요.',
        '고마워': '기꺼이 도와드렸습니다!',
        '고맙습니다': '별말씀을요! 저는 항상 준비되어 있습니다.',
        
        # 도움
        '도움': '음성 인식 결과를 요약하고, 분석하고, 설명해드릴 수 있습니다.',
        '뭐할 수 있어': '음성을 텍스트로 인식하고, 그 내용을 분석해서 정리해드릴 수 있어요!',
        
        # 시간/날씨
        '시간': f'현재 시간은 {time.strftime("%H:%M:%S")} 입니다.',
        '날씨': '죄송합니다. 실시간 날씨 정보는 제공할 수 없습니다. 기상청 웹사이트를 확인해주세요.',
        
        # 신원
        '누구': '저는 STT 보조 AI입니다. 당신의 음성을 텍스트로 변환하고 분석해드립니다.',
        '이름': '저는 특별한 이름이 없지만, STT 어시스턴트라고 생각하시면 됩니다.',
    }
    
    # 정확한 매칭 확인
    for keyword, response in responses.items():
        if keyword in prompt_lower:
            return response
    
    # 문장 길이에 따른 응답
    if len(prompt) < 5:
        return f"'{prompt}'... 좀 더 자세히 말씀해주실래요?"
    
    # 물음표가 있으면 질문으로 인식
    if '?' in prompt or '뭐' in prompt_lower or '뭘' in prompt_lower or '어떻게' in prompt_lower:
        words = prompt.split()
        if len(words) > 1:
            return f"'{' '.join(words[:3])}...'에 대해 이해했습니다. 유용하신 정보가 되길 바랍니다."
        else:
            return "그 질문에 대해 알려드리고 싶지만, 좀 더 구체적으로 말씀해주세요."
    
    # 기본 긍정 응답
    word_count = len(prompt.split())
    if word_count > 5:
        summary = ' '.join(prompt.split()[:3]) + '...'
        return f"좋은 정보네요! '{summary}'에 대해 기억하겠습니다."
    else:
        return f"'{prompt}'를 이해했습니다!"

# STT 클래스
class STT:
    """Faster WhisperModel과 speech_recognition을 사용하는 실시간 음성 인식 클래스입니다."""

    def __init__(self, model_size: str = "large", device: str = "cpu", compute_type: str = "float32",
                 language: str = "ko", logging_level: str = None):
        """STT 객체를 초기화합니다."""
        self.recorder = sr.Recognizer()
        self.data_queue = queue.Queue()
        self.transcription = ['']
        self.last_transcription = ""
        self.is_listening = True

        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.default_mic = self.setup_mic()

        self.model = WhisperModel(self.model_size, device=self.device, compute_type=self.compute_type)

        self.lock = threading.Lock()

        if logging_level:
            self.configure_logging(level=logging_level)

        self.thread = threading.Thread(target=self.transcribe)
        self.thread.daemon = True
        self.thread.start()

        logging.info("준비되었습니다!\n")
        print("준비되었습니다!\n")

    def transcribe(self):
        """큐에서 오디오 데이터를 꺼내어 텍스트로 변환합니다."""
        while self.is_listening:
            audio_data = self.data_queue.get()

            if audio_data == 'STOP':
                break

            try:
                segments, info = self.model.transcribe(audio_data, beam_size=5, language=self.language, vad_filter=True)
                for segment in segments:
                    text = segment.text.strip()
                    logging.info("[%.2fs -> %.2fs] %s" % (segment.start, segment.end, text))

                    with self.lock:
                        self.transcription.append(text)
                        self.last_transcription = text
                        stt_state['last_transcription'] = text
            except Exception as e:
                print(f"Transcription error: {e}")

            self.data_queue.task_done()
            time.sleep(0.25)

    def recorder_callback(self, _, audio_data):
        """녹음 콜백 함수입니다."""
        audio = io.BytesIO(audio_data.get_wav_data())
        self.data_queue.put(audio)

    def listen(self):
        """마이크로부터 입력을 받아 들으며 콜백을 등록합니다."""
        with sr.Microphone(device_index=self.default_mic) as source:
            self.recorder.adjust_for_ambient_noise(source)

        self.recorder.listen_in_background(source=source, callback=self.recorder_callback)

    def stop(self):
        """음성 인식을 중지합니다."""
        logging.info("중지 중...")
        logging.info(f"전체 인식 결과:\n {self.transcription}")
        self.is_listening = False
        self.data_queue.put("STOP")

    def get_last_transcription(self):
        """가장 최근 인식된 결과를 반환하고 비웁니다."""
        with self.lock:
            text = self.last_transcription
            self.last_transcription = ""
        return text

    @staticmethod
    def setup_mic():
        """마이크를 설정합니다."""
        p = pyaudio.PyAudio()
        default_device_index = None
        try:
            default_input = p.get_default_input_device_info()
            default_device_index = default_input["index"]
        except (IOError, OSError):
            logging.error("기본 입력 장치를 찾을 수 없습니다. 모든 입력 장치를 출력합니다:")
            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if info['maxInputChannels'] > 0:
                    logging.info(f"장치 인덱스: {i}, 장치 이름: {info['name']}")
                    if default_device_index is None:
                        default_device_index = i

        if default_device_index is None:
            print("입력 장치를 찾을 수 없습니다. 기본값 사용")
            return 0

        return default_device_index

    @staticmethod
    def configure_logging(level: str = "INFO"):
        """로그 레벨을 설정합니다."""
        levels = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL
        }
        logging.basicConfig(level=levels.get(level.upper(), logging.INFO))

@app.route('/api/login', methods=['POST'])
def login():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    
    if username in USERS and USERS[username] == password:
        return jsonify({
            'success': True,
            'message': '로그인 성공',
            'token': f'token_{username}',
            'username': username
        })
    else:
        return jsonify({
            'success': False,
            'message': '아이디 또는 비밀번호가 잘못되었습니다.'
        }), 401

@app.route('/api/signup', methods=['POST'])
def signup():
    data = request.json
    username = data.get('username')
    password = data.get('password')
    
    if not username or not password:
        return jsonify({
            'success': False,
            'message': '아이디와 비밀번호를 입력해주세요.'
        }), 400
    
    if username in USERS:
        return jsonify({
            'success': False,
            'message': '이미 존재하는 아이디입니다.'
        }), 409
    
    USERS[username] = password
    save_users(USERS)  # 파일에 저장
    
    return jsonify({
        'success': True,
        'message': '회원가입 성공',
        'token': f'token_{username}',
        'username': username
    })

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

@app.route('/api/start', methods=['POST'])
def start_stt():
    if stt_state['stt_instance'] is None:
        return jsonify({'status': 'error', 'message': 'STT not initialized'}), 500
    
    if stt_state['is_listening']:
        return jsonify({'status': 'already listening'})
    
    stt_state['is_listening'] = True
    stt_state['is_paused'] = False
    print("STT listening started")
    return jsonify({'status': 'started'})

@app.route('/api/stop', methods=['POST'])
def stop_stt():
    if stt_state['stt_instance']:
        stt_state['stt_instance'].stop()
    stt_state['is_listening'] = False
    stt_state['is_paused'] = False
    stt_state['stt_instance'] = None
    return jsonify({'status': 'stopped'})

@app.route('/api/pause', methods=['POST'])
def pause_stt():
    if stt_state['is_listening']:
        stt_state['is_paused'] = True
    return jsonify({'status': 'paused'})

@app.route('/api/resume', methods=['POST'])
def resume_stt():
    if stt_state['is_listening']:
        stt_state['is_paused'] = False
    return jsonify({'status': 'resumed'})

@app.route('/api/last_transcription', methods=['GET'])
def get_last_transcription():
    text = stt_state['last_transcription']
    stt_state['last_transcription'] = ''
    print(f"Returning transcription: {text}")
    return jsonify({'text': text})

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    prompt = data.get('prompt') or data.get('text', '')
    
    if not prompt:
        return jsonify({'success': False, 'message': 'prompt가 필요합니다'}), 400
    
    memo = ask_local_ai(prompt)
    return jsonify({'memo': memo})

if __name__ == '__main__':
    print("STT 모델 로드 중...")
    try:
        stt_state['stt_instance'] = STT(device="cpu", compute_type="float32")
        stt_state['stt_instance'].listen()
        print("STT 모델 로드 완료!")
    except Exception as e:
        print(f"STT 모델 로드 오류: {e}")
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
