import os
import time
import cv2
from ultralytics import YOLO

# Systempfade einrichten
PROJEKT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS_DIR = os.path.join(PROJEKT_ROOT, "runs", "detect")

def starte_video_pipeline(video_pfad):
    modell_pfad = os.path.join(RUNS_DIR, "yolo_verkehrszeichen_final", "weights", "best.pt")
    modell = YOLO(modell_pfad)

    KLASSEN_NAMEN = modell.names

    cap = cv2.VideoCapture(video_pfad)
    
    fenster_name = "Verkehrszeichenerkennung"
    cv2.namedWindow(fenster_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(fenster_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    breite = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    text_scale = 0.6 if breite > 1000 else 0.4
    thickness = 2 if breite > 1000 else 1

    candidate_dir = os.path.join(PROJEKT_ROOT, "loggings")
    os.makedirs(candidate_dir, exist_ok=True)
    log_file_path = os.path.join(PROJEKT_ROOT, "loggings.txt")
    
    image_counter = 0
    letzte_logs = {}

    while cap.isOpened():
        ret, frame = cap.read()          
        if not ret:
            break
            
        start_zeit = time.time()
        
        ergebnisse = modell(frame, verbose=False, conf=0.50, show_boxes=False)[0]
        
        end_zeit = time.time()
        latenz_ms = (end_zeit - start_zeit) * 1000
        
        aktuelle_zeit = time.time()
        
        for box in ergebnisse.boxes:
            coords = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            
            if cls_id == 0 and conf < 0.80:
                continue  # Ignoriere unsichere Stoppschilder da das Modell diese zu oft erkennt
                
            if cls_id == 2 and conf < 0.90:
                continue  # Ignoriere unsichere Geschwindigkeiten da diese oft Fehlerhaftsind
                
            x1, y1, x2, y2 = map(int, coords)
            klasse = KLASSEN_NAMEN.get(cls_id, f"ID: {cls_id}")            

            # Zeichnen der Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), thickness)
            cv2.putText(frame, f"{klasse} ({conf*100:.0f}%)", (x1, y1 - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 255, 0), thickness)
            
            # Logging & Screenshots
            if klasse not in letzte_logs or (aktuelle_zeit - letzte_logs[klasse] > 8.0):
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                log_eintrag = f"[{timestamp}] Klasse: {klasse} | Konfidenz: {conf*100:.2f}% | Latenz: {latenz_ms:.2f}ms\n"
                
                with open(log_file_path, "a") as f:
                    f.write(log_eintrag)
                
                image_counter += 1
                datei_name = f"{image_counter}_{klasse}_{int(conf*100)}p.jpg"
                cv2.imwrite(os.path.join(candidate_dir, datei_name), frame)
                
                letzte_logs[klasse] = aktuelle_zeit
            
        # Telemetrie-Daten einblenden
        fps = 1000.0 / latenz_ms if latenz_ms > 0 else 0
        cv2.putText(frame, f"Echtzeit-Pipeline", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 165, 255), thickness)
        cv2.putText(frame, f"Pipeline Latency: {latenz_ms:.1f} ms", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 165, 255), thickness)
        cv2.putText(frame, f"Verarbeitungsgeschwindigkeit: {fps:.1f} FPS", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, text_scale, (0, 165, 255), thickness)
        
        cv2.imshow(fenster_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    starte_video_pipeline(os.path.join(PROJEKT_ROOT, "testvideo.mov"))