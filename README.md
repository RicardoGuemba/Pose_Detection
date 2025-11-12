<<<<<<< HEAD
# Sistema de Detecção e Rastreamento de Embalagens

Sistema de visão computacional para rastreamento e contagem de embalagens em ambiente fabril, detectando a trilha completa: pega no pallet → registro no leitor de código de barras → depósito na caixa.

## Requisitos

- Python 3.8+
- CUDA (opcional, para GPU)

## Instalação

1. Instale as dependências:
```bash
pip install -r requirements.txt
```

## Estrutura do Projeto

```
Pose_Detection/
├── Modelos/
│   ├── yolov8n.pt          # Modelo de pose detection
│   ├── best.pt              # Modelo de segmentação (embalagem e caixa)
│   └── data.yaml            # Configuração das classes
├── Videos/                  # Vídeos para processamento
├── app.py                   # Aplicação Flask principal
├── detector.py              # Módulo de detecção
├── tracker.py               # Módulo de rastreamento
├── event_detector.py        # Detector de eventos da trilha
├── templates/
│   └── index.html          # Interface web
└── static/
    └── style.css           # Estilos CSS
```

## Uso

1. Inicie o servidor:
```bash
python app.py
```

2. Acesse a interface no navegador:
```
http://localhost:5001
```

**Nota:** A porta foi alterada para 5001 porque a porta 5000 pode estar ocupada pelo AirPlay Receiver no macOS. Se precisar usar outra porta, altere a variável `PORT` no arquivo `app.py`.

3. Na interface:
   - Selecione a fonte de vídeo (arquivo ou streaming)
   - Escolha o vídeo desejado (se arquivo)
   - Clique em "Iniciar" para começar o processamento
   - Use "Pausar" para pausar/retomar
   - Use "Parar" para finalizar
   - Use "Salvar Detecções" para salvar estatísticas

## Funcionalidades

- **Detecção de Pose**: Detecta poses humanas usando YOLOv8
- **Detecção de Embalagens e Caixas**: Usa modelo de segmentação YOLOv11
- **Rastreamento**: Rastreia embalagens usando DeepSORT
- **Detecção de Eventos**: Identifica a trilha completa:
  - Embalagem pega no pallet
  - Embalagem registrada no leitor (região central)
  - Embalagem depositada na caixa
- **Contagem**: Contabiliza apenas embalagens que completaram toda a trilha

## Configuração de Regiões

As regiões de interesse (pallet, leitor, caixa) podem ser ajustadas no arquivo `event_detector.py` na classe `EventDetector`.

## Notas

- O sistema processa vídeos em tempo real (~30 FPS)
- As estatísticas são atualizadas a cada segundo na interface
- Os dados podem ser salvos em formato JSON

=======
# Pose_Detection
Repositório para desenvolvimento de modelos de pose detection e contagem de eventos usando visão computacional
>>>>>>> 18fe65b798439f411971bb5036602e1177ce32d4
