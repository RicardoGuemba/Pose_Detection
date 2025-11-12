import cv2
import numpy as np
from ultralytics import YOLO
from typing import List, Tuple, Dict, Optional
import torch
import os

class Detector:
    """Classe para detecção de pose, embalagem e caixa usando modelos YOLO"""
    
    def __init__(self, pose_model_path: str, seg_model_path: str, data_yaml_path: str):
        """
        Inicializa os modelos de detecção
        
        Args:
            pose_model_path: Caminho para o modelo de pose detection (yolov8n.pt)
            seg_model_path: Caminho para o modelo de segmentação (best.pt)
            data_yaml_path: Caminho para o arquivo data.yaml
        """
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Usando dispositivo: {self.device}")
        
        # Carrega modelo de pose detection
        self.pose_model = YOLO(pose_model_path)
        self.pose_model.to(self.device)
        
        # Carrega modelo de segmentação (embalagem e caixa)
        self.seg_model = YOLO(seg_model_path)
        self.seg_model.to(self.device)
        
        # Classes do modelo de segmentação
        self.class_names = ['Caixa', 'Embalagem']
        self.embalagem_class_id = 1  # Embalagem
        self.caixa_class_id = 0  # Caixa
        
    def detect(self, frame: np.ndarray) -> Dict:
        """
        Realiza detecções em um frame
        
        Args:
            frame: Frame de vídeo (BGR)
            
        Returns:
            Dicionário com detecções de pose, embalagens e caixas
        """
        results = {
            'poses': [],
            'embalagens': [],
            'caixas': [],
            'frame': frame.copy()
        }
        
        # Detecção de pose
        pose_results = self.pose_model(frame, imgsz=640, verbose=False)
        for result in pose_results:
            if result.keypoints is not None:
                for kp in result.keypoints.data:
                    if len(kp) > 0:
                        # Extrai keypoints válidos (x, y, confidence)
                        keypoints = []
                        for i in range(len(kp)):
                            if kp[i][2] > 0.5:  # confidence threshold
                                keypoints.append({
                                    'x': float(kp[i][0]),
                                    'y': float(kp[i][1]),
                                    'confidence': float(kp[i][2])
                                })
                        if keypoints:
                            results['poses'].append({
                                'keypoints': keypoints,
                                'bbox': result.boxes.xyxy[0].cpu().numpy().tolist() if len(result.boxes) > 0 else None
                            })
        
        # Detecção de segmentação (embalagem e caixa)
        seg_results = self.seg_model(frame, imgsz=640, verbose=False)
        for result in seg_results:
            num_detections = len(result.boxes) if result.boxes is not None else 0
            
            if num_detections == 0:
                continue
            
            # Verifica se há máscaras
            has_masks = result.masks is not None and len(result.masks.data) > 0
            
            for i in range(num_detections):
                class_id = int(result.boxes.cls[i])
                confidence = float(result.boxes.conf[i])
                bbox = result.boxes.xyxy[i].cpu().numpy()
                
                detection = {
                    'class_id': class_id,
                    'class_name': self.class_names[class_id] if class_id < len(self.class_names) else 'Unknown',
                    'confidence': confidence,
                    'bbox': bbox.tolist(),
                    'mask': None,
                    'contour': []
                }
                
                # Processa máscara se disponível
                if has_masks and i < len(result.masks.data):
                    mask = result.masks.data[i]
                    mask_np = mask.cpu().numpy()
                    mask_resized = cv2.resize(mask_np, (frame.shape[1], frame.shape[0]))
                    mask_uint8 = (mask_resized * 255).astype(np.uint8)
                    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    detection['mask'] = mask_uint8
                    detection['contour'] = contours[0].tolist() if len(contours) > 0 else []
                
                if class_id == self.embalagem_class_id:
                    results['embalagens'].append(detection)
                elif class_id == self.caixa_class_id:
                    results['caixas'].append(detection)
        
        return results
    
    def draw_detections(self, frame: np.ndarray, detections: Dict) -> np.ndarray:
        """
        Desenha as detecções no frame
        
        Args:
            frame: Frame original
            detections: Dicionário com detecções
            
        Returns:
            Frame com detecções desenhadas
        """
        output_frame = frame.copy()
        
        # Desenha poses
        for pose in detections['poses']:
            if pose['keypoints']:
                # Desenha keypoints
                for kp in pose['keypoints']:
                    cv2.circle(output_frame, (int(kp['x']), int(kp['y'])), 5, (0, 255, 0), -1)
        
        # Desenha embalagens
        for emb in detections['embalagens']:
            bbox = emb['bbox']
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(output_frame, f"Embalagem {emb['confidence']:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            if emb['mask'] is not None:
                # Desenha máscara com transparência
                mask_colored = np.zeros_like(output_frame)
                mask_colored[emb['mask'] > 128] = [255, 0, 0]
                output_frame = cv2.addWeighted(output_frame, 0.7, mask_colored, 0.3, 0)
        
        # Desenha caixas
        for caixa in detections['caixas']:
            bbox = caixa['bbox']
            x1, y1, x2, y2 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(output_frame, f"Caixa {caixa['confidence']:.2f}", 
                       (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            if caixa['mask'] is not None:
                # Desenha máscara com transparência
                mask_colored = np.zeros_like(output_frame)
                mask_colored[caixa['mask'] > 128] = [0, 255, 0]
                output_frame = cv2.addWeighted(output_frame, 0.7, mask_colored, 0.3, 0)
        
        return output_frame

