# Patch para compatibilidade com PyTorch 2.6+ (deve ser antes de qualquer import do torch)
import torch

# Patch para torch.load - desabilita weights_only para permitir carregar modelos YOLO
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    # Sempre usa weights_only=False para modelos YOLO
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

from flask import Flask, render_template, Response, jsonify, request
import cv2
import threading
import time
import os
from detector import Detector
from tracker import EmbalagemTracker
from event_detector import EventDetector
import numpy as np

app = Flask(__name__)

# Configurações globais
MODELOS_DIR = "Modelos"
POSE_MODEL = os.path.join(MODELOS_DIR, "yolov8n.pt")
SEG_MODEL = os.path.join(MODELOS_DIR, "best.pt")
DATA_YAML = os.path.join(MODELOS_DIR, "data.yaml")
VIDEO_DEFAULT = "Videos/Embalagem_Expedita_out_2.mp4"

# Estado global do sistema
class SystemState:
    def __init__(self):
        self.is_running = False
        self.is_paused = False
        self.current_video = None
        self.video_source = None  # 'video' ou 'stream'
        self.cap = None
        self.frame_count = 0
        self.total_depositadas = 0
        self.detector = None
        self.tracker = None
        self.event_detector = None
        self.current_frame = None
        self.lock = threading.Lock()
        
    def reset(self):
        """Reseta o estado do sistema"""
        self.is_running = False
        self.is_paused = False
        self.frame_count = 0
        self.total_depositadas = 0
        if self.cap is not None:
            self.cap.release()
        self.cap = None
        self.current_frame = None

state = SystemState()

def initialize_models():
    """Inicializa os modelos de detecção"""
    if state.detector is None:
        try:
            print("Carregando modelos...")
            state.detector = Detector(POSE_MODEL, SEG_MODEL, DATA_YAML)
            print("Modelos carregados!")
        except Exception as e:
            print(f"AVISO: Erro ao carregar modelos na inicialização: {e}")
            print("Os modelos serão carregados quando você iniciar o processamento.")
            state.detector = None

def process_video():
    """Thread para processar vídeo"""
    global state
    
    while state.is_running:
        if state.is_paused:
            time.sleep(0.1)
            continue
        
        if state.cap is None:
            time.sleep(0.1)
            continue
        
        ret, frame = state.cap.read()
        if not ret:
            if state.video_source == 'video':
                # Fim do vídeo, reinicia ou para
                state.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                time.sleep(0.1)
                continue
        
        state.frame_count += 1
        
        # Realiza detecções
        detections = state.detector.detect(frame)
        
        # Rastreia embalagens
        tracked_embalagens = state.tracker.update(detections['embalagens'], frame)
        
        # Detecta eventos
        tracked_embalagens, novas_depositadas = state.event_detector.detect_events(
            tracked_embalagens, detections['caixas'], state.frame_count
        )
        
        # Atualiza estados no tracker
        for obj in tracked_embalagens:
            track_id = obj['track_id']
            state_obj = obj['state']
            if track_id in state.tracker.track_states:
                if state_obj['pega'] and state.tracker.track_states[track_id]['frame_pega'] is None:
                    state.tracker.update_track_state(track_id, 'pega', state.frame_count)
                if state_obj['registrada'] and state.tracker.track_states[track_id]['frame_registrada'] is None:
                    state.tracker.update_track_state(track_id, 'registrada', state.frame_count)
                if state_obj['depositada'] and state.tracker.track_states[track_id]['frame_depositada'] is None:
                    state.tracker.update_track_state(track_id, 'depositada', state.frame_count)
        
        state.total_depositadas += novas_depositadas
        
        # Desenha detecções
        output_frame = state.detector.draw_detections(frame, detections)
        output_frame = state.tracker.draw_tracks(output_frame, tracked_embalagens)
        
        # Desenha regiões (opcional, para debug)
        # output_frame = state.event_detector.draw_regions(output_frame)
        
        # Adiciona informações no frame
        cv2.putText(output_frame, f"Frame: {state.frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(output_frame, f"Depositadas: {state.total_depositadas}", (10, 70),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(output_frame, f"Rastreadas: {len(tracked_embalagens)}", (10, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        
        with state.lock:
            state.current_frame = output_frame
        
        # Controla FPS
        time.sleep(1/30)  # ~30 FPS

def generate_frames():
    """Gera frames para streaming"""
    while True:
        with state.lock:
            if state.current_frame is not None:
                frame = state.current_frame.copy()
            else:
                # Frame preto se não houver processamento
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(frame, "Aguardando...", (200, 240),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Endpoint para streaming de vídeo"""
    return Response(generate_frames(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start', methods=['POST'])
def start():
    """Inicia o processamento"""
    global state
    
    data = request.json
    source_type = data.get('source', 'video')
    video_path = data.get('video_path', VIDEO_DEFAULT)
    
    if state.is_running:
        return jsonify({'status': 'error', 'message': 'Sistema já está em execução'})
    
    # Inicializa modelos se necessário
    initialize_models()
    
    # Configura fonte de vídeo
    if source_type == 'video':
        if not os.path.exists(video_path):
            return jsonify({'status': 'error', 'message': f'Vídeo não encontrado: {video_path}'})
        state.cap = cv2.VideoCapture(video_path)
        state.video_source = 'video'
        state.current_video = video_path
    else:  # stream
        # Para streaming, use 0 para webcam ou URL para IP camera
        stream_url = data.get('stream_url', 0)
        state.cap = cv2.VideoCapture(stream_url)
        state.video_source = 'stream'
    
    if not state.cap.isOpened():
        return jsonify({'status': 'error', 'message': 'Não foi possível abrir a fonte de vídeo'})
    
    # Obtém dimensões do frame
    width = int(state.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(state.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Inicializa tracker e event detector
    state.tracker = EmbalagemTracker()
    state.event_detector = EventDetector(width, height)
    
    # Reseta contadores
    state.frame_count = 0
    state.total_depositadas = 0
    
    # Inicia processamento
    state.is_running = True
    state.is_paused = False
    
    # Inicia thread de processamento
    thread = threading.Thread(target=process_video, daemon=True)
    thread.start()
    
    return jsonify({'status': 'success', 'message': 'Processamento iniciado'})

@app.route('/stop', methods=['POST'])
def stop():
    """Para o processamento"""
    global state
    
    state.is_running = False
    state.is_paused = False
    
    if state.cap is not None:
        state.cap.release()
        state.cap = None
    
    return jsonify({'status': 'success', 'message': 'Processamento parado'})

@app.route('/pause', methods=['POST'])
def pause():
    """Pausa/despausa o processamento"""
    global state
    
    if not state.is_running:
        return jsonify({'status': 'error', 'message': 'Sistema não está em execução'})
    
    state.is_paused = not state.is_paused
    action = 'pausado' if state.is_paused else 'retomado'
    
    return jsonify({'status': 'success', 'message': f'Processamento {action}', 'paused': state.is_paused})

@app.route('/stats', methods=['GET'])
def stats():
    """Retorna estatísticas do processamento"""
    global state
    
    return jsonify({
        'is_running': state.is_running,
        'is_paused': state.is_paused,
        'frame_count': state.frame_count,
        'total_depositadas': state.total_depositadas,
        'video_source': state.video_source,
        'current_video': state.current_video
    })

@app.route('/save', methods=['POST'])
def save():
    """Salva as detecções (estatísticas)"""
    global state
    
    data = {
        'total_depositadas': state.total_depositadas,
        'frame_count': state.frame_count,
        'video_source': state.video_source,
        'current_video': state.current_video,
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    # Salva em arquivo JSON simples
    import json
    filename = f"detections_{int(time.time())}.json"
    with open(filename, 'w') as f:
        json.dump(data, f, indent=2)
    
    return jsonify({'status': 'success', 'message': f'Dados salvos em {filename}', 'data': data})

@app.route('/videos', methods=['GET'])
def list_videos():
    """Lista vídeos disponíveis"""
    videos_dir = "Videos"
    videos = []
    
    if os.path.exists(videos_dir):
        for file in os.listdir(videos_dir):
            if file.endswith(('.mp4', '.mov', '.avi')):
                videos.append(file)
    
    return jsonify({'videos': videos})

if __name__ == '__main__':
    # Inicializa modelos na startup (opcional - pode ser carregado depois)
    try:
        initialize_models()
    except Exception as e:
        print(f"AVISO: Não foi possível carregar modelos na inicialização: {e}")
        print("Você ainda pode usar a interface. Os modelos serão carregados ao iniciar o processamento.")
    
    # Porta padrão - pode ser alterada se necessário
    PORT = 5001  # Porta 5000 pode estar ocupada pelo AirPlay no macOS
    
    print("\n" + "="*50)
    print("Servidor Flask iniciando...")
    print("="*50)
    print(f"\nAcesse no navegador:")
    print(f"  http://localhost:{PORT}")
    print(f"  ou")
    print(f"  http://127.0.0.1:{PORT}")
    print("\n" + "="*50 + "\n")
    
    try:
        app.run(host='0.0.0.0', port=PORT, debug=True, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\nServidor encerrado pelo usuário.")
    except Exception as e:
        print(f"\nErro ao iniciar servidor: {e}")
        import traceback
        traceback.print_exc()

