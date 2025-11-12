import numpy as np
from typing import List, Dict, Tuple, Optional
import cv2

class EventDetector:
    """Classe para detectar eventos na trilha: pega, registra, deposita"""
    
    def __init__(self, frame_width: int, frame_height: int):
        """
        Inicializa o detector de eventos
        
        Args:
            frame_width: Largura do frame
            frame_height: Altura do frame
        """
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # Define regiões de interesse (podem ser ajustadas)
        # Região do pallet (geralmente parte inferior esquerda)
        self.pallet_region = {
            'x1': 0,
            'y1': int(frame_height * 0.6),
            'x2': int(frame_width * 0.4),
            'y2': frame_height
        }
        
        # Região do leitor de código de barras (luz vermelha - centro)
        self.leitor_region = {
            'x1': int(frame_width * 0.3),
            'y1': int(frame_height * 0.3),
            'x2': int(frame_width * 0.7),
            'y2': int(frame_height * 0.7)
        }
        
        # Região da caixa (geralmente parte inferior direita)
        self.caixa_region = {
            'x1': int(frame_width * 0.5),
            'y1': int(frame_height * 0.5),
            'x2': frame_width,
            'y2': frame_height
        }
        
        # Thresholds para detecção
        self.overlap_threshold = 0.3  # Overlap mínimo para considerar dentro da região
        
    def is_in_region(self, bbox: List[float], region: Dict) -> bool:
        """
        Verifica se uma bounding box está dentro de uma região
        
        Args:
            bbox: [x1, y1, x2, y2]
            region: {'x1', 'y1', 'x2', 'y2'}
            
        Returns:
            True se a bbox está na região
        """
        x1, y1, x2, y2 = bbox
        rx1, ry1, rx2, ry2 = region['x1'], region['y1'], region['x2'], region['y2']
        
        # Calcula interseção
        inter_x1 = max(x1, rx1)
        inter_y1 = max(y1, ry1)
        inter_x2 = min(x2, rx2)
        inter_y2 = min(y2, ry2)
        
        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return False
        
        # Calcula área de interseção
        inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
        bbox_area = (x2 - x1) * (y2 - y1)
        
        # Verifica se overlap é suficiente
        overlap = inter_area / bbox_area if bbox_area > 0 else 0
        return overlap >= self.overlap_threshold
    
    def detect_events(self, tracked_objects: List[Dict], caixas: List[Dict], 
                     frame_number: int) -> Tuple[List[Dict], int]:
        """
        Detecta eventos na trilha de cada embalagem rastreada
        
        Args:
            tracked_objects: Lista de objetos rastreados
            caixas: Lista de detecções de caixas
            frame_number: Número do frame atual
            
        Returns:
            Tupla (tracked_objects_atualizados, contagem_depositadas)
        """
        contagem_depositadas = 0
        
        for obj in tracked_objects:
            track_id = obj['track_id']
            bbox = obj['bbox']
            state = obj['state']
            
            # Detecta se foi pega no pallet
            if not state['pega']:
                if self.is_in_region(bbox, self.pallet_region):
                    # Verifica se há pose próxima (mão segurando)
                    # Por enquanto, apenas verifica região
                    state['pega'] = True
                    state['frame_pega'] = frame_number
            
            # Detecta se passou pelo leitor (região central)
            if state['pega'] and not state['registrada']:
                if self.is_in_region(bbox, self.leitor_region):
                    state['registrada'] = True
                    state['frame_registrada'] = frame_number
            
            # Detecta se foi depositada na caixa
            # Só conta se a trilha completa foi detectada (pega -> registrada -> depositada)
            if state['pega'] and state['registrada'] and not state['depositada']:
                # Verifica se está próxima de alguma caixa
                for caixa in caixas:
                    caixa_bbox = caixa['bbox']
                    if self.is_bbox_near(bbox, caixa_bbox, threshold=50):
                        # Verifica se está dentro da região da caixa
                        if self.is_in_region(bbox, {
                            'x1': caixa_bbox[0],
                            'y1': caixa_bbox[1],
                            'x2': caixa_bbox[2],
                            'y2': caixa_bbox[3]
                        }):
                            state['depositada'] = True
                            state['frame_depositada'] = frame_number
                            # Só conta se completou toda a trilha
                            contagem_depositadas += 1
                            break
        
        return tracked_objects, contagem_depositadas
    
    def is_bbox_near(self, bbox1: List[float], bbox2: List[float], threshold: float = 50) -> bool:
        """
        Verifica se duas bounding boxes estão próximas
        
        Args:
            bbox1: Primeira bbox [x1, y1, x2, y2]
            bbox2: Segunda bbox [x1, y1, x2, y2]
            threshold: Distância máxima em pixels
            
        Returns:
            True se estão próximas
        """
        # Calcula centros
        cx1 = (bbox1[0] + bbox1[2]) / 2
        cy1 = (bbox1[1] + bbox1[3]) / 2
        cx2 = (bbox2[0] + bbox2[2]) / 2
        cy2 = (bbox2[1] + bbox2[3]) / 2
        
        # Calcula distância
        distance = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
        return distance <= threshold
    
    def draw_regions(self, frame: np.ndarray) -> np.ndarray:
        """
        Desenha as regiões de interesse no frame (para debug)
        
        Args:
            frame: Frame original
            
        Returns:
            Frame com regiões desenhadas
        """
        output_frame = frame.copy()
        
        # Desenha região do pallet (azul)
        cv2.rectangle(output_frame, 
                     (self.pallet_region['x1'], self.pallet_region['y1']),
                     (self.pallet_region['x2'], self.pallet_region['y2']),
                     (255, 0, 0), 2)
        cv2.putText(output_frame, "PALLET", 
                   (self.pallet_region['x1'], self.pallet_region['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Desenha região do leitor (vermelho)
        cv2.rectangle(output_frame,
                     (self.leitor_region['x1'], self.leitor_region['y1']),
                     (self.leitor_region['x2'], self.leitor_region['y2']),
                     (0, 0, 255), 2)
        cv2.putText(output_frame, "LEITOR", 
                   (self.leitor_region['x1'], self.leitor_region['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # Desenha região da caixa (verde)
        cv2.rectangle(output_frame,
                     (self.caixa_region['x1'], self.caixa_region['y1']),
                     (self.caixa_region['x2'], self.caixa_region['y2']),
                     (0, 255, 0), 2)
        cv2.putText(output_frame, "CAIXA", 
                   (self.caixa_region['x1'], self.caixa_region['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output_frame

