#!/usr/bin/env python3
"""
Script de teste para verificar se os modelos funcionam com o vídeo
Sem interface web - apenas processamento direto
"""

# Patch para compatibilidade com PyTorch 2.6+
import torch
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import cv2
import os
import sys
from detector import Detector
from tracker import EmbalagemTracker
from event_detector import EventDetector

def test_video(video_path, max_frames=100):
    """
    Testa o processamento de vídeo
    
    Args:
        video_path: Caminho para o vídeo
        max_frames: Número máximo de frames para processar (0 = todos)
    """
    print("="*60)
    print("TESTE DE PROCESSAMENTO DE VÍDEO")
    print("="*60)
    
    # Verifica se o vídeo existe
    if not os.path.exists(video_path):
        print(f"ERRO: Vídeo não encontrado: {video_path}")
        return False
    
    print(f"\nVídeo: {video_path}")
    
    # Carrega vídeo
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("ERRO: Não foi possível abrir o vídeo")
        return False
    
    # Obtém informações do vídeo
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Resolução: {width}x{height}")
    print(f"FPS: {fps}")
    print(f"Total de frames: {total_frames}")
    
    if max_frames > 0:
        print(f"Processando apenas os primeiros {max_frames} frames...")
    
    # Inicializa modelos
    print("\n" + "-"*60)
    print("Carregando modelos...")
    print("-"*60)
    
    try:
        detector = Detector(
            "Modelos/yolov8n.pt",
            "Modelos/best.pt",
            "Modelos/data.yaml"
        )
        print("✓ Modelos carregados com sucesso!")
    except Exception as e:
        print(f"✗ ERRO ao carregar modelos: {e}")
        import traceback
        traceback.print_exc()
        cap.release()
        return False
    
    # Inicializa tracker e event detector
    tracker = EmbalagemTracker()
    event_detector = EventDetector(width, height)
    
    print("\n" + "-"*60)
    print("Processando frames...")
    print("-"*60)
    
    frame_count = 0
    total_depositadas = 0
    frames_com_deteccoes = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            if max_frames > 0 and frame_count > max_frames:
                break
            
            # Realiza detecções
            detections = detector.detect(frame)
            
            # Conta detecções
            num_poses = len(detections['poses'])
            num_embalagens = len(detections['embalagens'])
            num_caixas = len(detections['caixas'])
            
            if num_poses > 0 or num_embalagens > 0 or num_caixas > 0:
                frames_com_deteccoes += 1
            
            # Rastreia embalagens
            tracked_embalagens = tracker.update(detections['embalagens'], frame)
            
            # Detecta eventos
            tracked_embalagens, novas_depositadas = event_detector.detect_events(
                tracked_embalagens, detections['caixas'], frame_count
            )
            
            total_depositadas += novas_depositadas
            
            # Mostra progresso a cada 30 frames
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}/{total_frames if max_frames == 0 else max_frames} | "
                      f"Poses: {num_poses} | Embalagens: {num_embalagens} | "
                      f"Caixas: {num_caixas} | Rastreadas: {len(tracked_embalagens)} | "
                      f"Depositadas: {total_depositadas}")
            
            # Desenha detecções (opcional - para visualização)
            output_frame = detector.draw_detections(frame, detections)
            output_frame = tracker.draw_tracks(output_frame, tracked_embalagens)
            
            # Adiciona informações no frame
            cv2.putText(output_frame, f"Frame: {frame_count}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            cv2.putText(output_frame, f"Depositadas: {total_depositadas}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(output_frame, f"Rastreadas: {len(tracked_embalagens)}", (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
            
            # Mostra frame (opcional - descomente para ver)
            # cv2.imshow('Teste', output_frame)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
            #     break
    
    except KeyboardInterrupt:
        print("\n\nProcessamento interrompido pelo usuário.")
    except Exception as e:
        print(f"\n\nERRO durante processamento: {e}")
        import traceback
        traceback.print_exc()
    finally:
        cap.release()
        # cv2.destroyAllWindows()
    
    # Resultados finais
    print("\n" + "="*60)
    print("RESULTADOS DO TESTE")
    print("="*60)
    print(f"Frames processados: {frame_count}")
    print(f"Frames com detecções: {frames_com_deteccoes}")
    print(f"Taxa de detecção: {(frames_com_deteccoes/frame_count*100):.1f}%" if frame_count > 0 else "0%")
    print(f"Embalagens depositadas (total): {total_depositadas}")
    print("="*60)
    
    if frames_com_deteccoes > 0:
        print("\n✓ TESTE PASSOU: Modelos estão funcionando!")
        return True
    else:
        print("\n✗ TESTE FALHOU: Nenhuma detecção encontrada")
        return False

if __name__ == '__main__':
    # Vídeo padrão para teste
    video_path = "Videos/Embalagem_Expedita_out_2.mp4"
    
    # Permite passar o vídeo como argumento
    if len(sys.argv) > 1:
        video_path = sys.argv[1]
    
    # Permite passar número máximo de frames
    max_frames = 100
    if len(sys.argv) > 2:
        max_frames = int(sys.argv[2])
    
    success = test_video(video_path, max_frames)
    sys.exit(0 if success else 1)

