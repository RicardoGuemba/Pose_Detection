import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
from typing import List, Dict, Tuple, Optional
import cv2

class EmbalagemTracker:
    """Classe para rastreamento de embalagens usando DeepSORT"""
    
    def __init__(self, max_age: int = 30, n_init: int = 3):
        """
        Inicializa o tracker
        
        Args:
            max_age: Número máximo de frames sem detecção antes de remover o track
            n_init: Número de detecções consecutivas necessárias para iniciar um track
        """
        self.tracker = DeepSort(
            max_age=max_age,
            n_init=n_init,
            nms_max_overlap=1.0,
            max_cosine_distance=0.4,
            nn_budget=None
        )
        self.track_history = {}  # Histórico de posições por track_id
        self.track_states = {}  # Estados dos tracks (pega, registrada, depositada)
        
    def update(self, detections: List[Dict], frame: np.ndarray) -> List[Dict]:
        """
        Atualiza o tracker com novas detecções
        
        Args:
            detections: Lista de detecções de embalagens
            frame: Frame atual
            
        Returns:
            Lista de tracks atualizados
        """
        # Prepara detecções no formato DeepSORT: List[ Tuple[ List[float], float, str ] ]
        # Formato: ( [left, top, width, height], confidence, detection_class)
        dets = []
        for det in detections:
            bbox = det['bbox']
            # Garante que bbox tem 4 valores (x1, y1, x2, y2)
            if isinstance(bbox, (list, tuple, np.ndarray)) and len(bbox) >= 4:
                x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                # Converte para formato [left, top, width, height]
                left = x1
                top = y1
                width = x2 - x1
                height = y2 - y1
                confidence = float(det['confidence'])
                class_name = det.get('class_name', 'embalagem')
                # Formato: ( [left, top, width, height], confidence, class_name )
                dets.append(([left, top, width, height], confidence, class_name))
        
        # Atualiza tracker
        if len(dets) > 0:
            tracks = self.tracker.update_tracks(dets, frame=frame)
        else:
            # Lista vazia quando não há detecções
            tracks = self.tracker.update_tracks([], frame=frame)
        
        # Processa tracks
        tracked_objects = []
        for track in tracks:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb()
            
            # Calcula centro da bounding box
            center_x = (ltrb[0] + ltrb[2]) / 2
            center_y = (ltrb[1] + ltrb[3]) / 2
            
            # Atualiza histórico
            if track_id not in self.track_history:
                self.track_history[track_id] = []
                self.track_states[track_id] = {
                    'pega': False,
                    'registrada': False,
                    'depositada': False,
                    'frame_pega': None,
                    'frame_registrada': None,
                    'frame_depositada': None
                }
            
            self.track_history[track_id].append({
                'center': (center_x, center_y),
                'bbox': ltrb.tolist(),
                'frame': len(self.track_history[track_id])
            })
            
            # Mantém apenas últimos 100 pontos no histórico
            if len(self.track_history[track_id]) > 100:
                self.track_history[track_id] = self.track_history[track_id][-100:]
            
            tracked_objects.append({
                'track_id': track_id,
                'bbox': ltrb.tolist(),
                'center': (center_x, center_y),
                'state': self.track_states[track_id].copy(),
                'history': self.track_history[track_id][-20:]  # Últimos 20 pontos
            })
        
        # Remove tracks antigos que não estão mais ativos
        active_track_ids = {obj['track_id'] for obj in tracked_objects}
        for track_id in list(self.track_history.keys()):
            if track_id not in active_track_ids:
                # Mantém histórico por mais alguns frames antes de remover
                if len(self.track_history[track_id]) > 0:
                    # Remove apenas se não foi completado
                    if not self.track_states[track_id]['depositada']:
                        # Remove após alguns frames
                        pass
        
        return tracked_objects
    
    def get_track_state(self, track_id: int) -> Dict:
        """Retorna o estado atual de um track"""
        return self.track_states.get(track_id, {
            'pega': False,
            'registrada': False,
            'depositada': False
        })
    
    def update_track_state(self, track_id: int, state_key: str, frame_number: int):
        """Atualiza o estado de um track"""
        if track_id in self.track_states:
            self.track_states[track_id][state_key] = True
            self.track_states[track_id][f'frame_{state_key}'] = frame_number
    
    def draw_tracks(self, frame: np.ndarray, tracked_objects: List[Dict]) -> np.ndarray:
        """
        Desenha os tracks no frame
        
        Args:
            frame: Frame original
            tracked_objects: Lista de objetos rastreados
            
        Returns:
            Frame com tracks desenhados
        """
        output_frame = frame.copy()
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            bbox = obj['bbox']
            state = obj['state']
            
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            
            # Cor baseada no estado
            if state['depositada']:
                color = (0, 255, 0)  # Verde - completado
            elif state['registrada']:
                color = (255, 255, 0)  # Amarelo - registrada
            elif state['pega']:
                color = (255, 165, 0)  # Laranja - pega
            else:
                color = (255, 0, 0)  # Vermelho - apenas detectada
            
            # Desenha bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), color, 2)
            
            # Desenha ID do track
            label = f"ID:{track_id}"
            if state['pega']:
                label += " [PEGA]"
            if state['registrada']:
                label += " [REG]"
            if state['depositada']:
                label += " [DEP]"
            
            cv2.putText(output_frame, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Desenha trajetória
            if len(obj['history']) > 1:
                points = [(int(p['center'][0]), int(p['center'][1])) for p in obj['history']]
                for i in range(1, len(points)):
                    alpha = i / len(points)
                    cv2.line(output_frame, points[i-1], points[i], color, 2)
        
        return output_frame

