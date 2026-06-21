import os
from ultralytics import YOLO

# Pfade definieren
CODE_ORDNER = os.path.dirname(os.path.abspath(__file__))
PROJEKT_ROOT = os.path.abspath(os.path.join(CODE_ORDNER, ".."))
KONFIG_PFAD = os.path.join(PROJEKT_ROOT, "data.yaml")

def starte_training():
    print("Starte YOLO-Modelltraining ")
    print(f"Lade Konfiguration aus: {KONFIG_PFAD}")
    
    # kleinstes Modell: yolov8n.pt / da ressourceneffizient
    modell = YOLO("yolov8n.pt")
    
    # Trainingsparameter festlegen
    modell.train(
            data="/Users/rieglerk/Code/TrafficSignDetection/data.yaml",
            epochs=30,               
            imgsz=640,
            batch=16,
            device="mps",
            augment=True,           
            optimizer="AdamW",     
            project="/Users/rieglerk/Code/TrafficSignDetection/runs/detect",
            name="yolo_verkehrszeichen_final"
        )
    

    print("\n Training beendet! Die Gewichte wurden unter 'runs/detect/yolo_verkehrszeichen' gesichert.")

if __name__ == "__main__":
    starte_training()