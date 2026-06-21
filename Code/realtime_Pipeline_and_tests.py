import os
import time
import numpy as np
import cv2
from ultralytics import YOLO

# Pfade definierren
PROJEKT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUNS_DIR = os.path.join(PROJEKT_ROOT, "runs", "detect")

# Klassen definieren
KLASSEN_NAMEN = {
    0: "Stoppschild",
    1: "Vorfahrt gewaehren",
    2: "Geschwindigkeitsbegrenzung",
    3: "Gefahrenzeichen"
}

def simuliere_nacht_licht(bild):
    """Simuliert eine realistische Nachtumgebung"""
    # Bild in den HSV-Farbraum konvertieren
    hsv = cv2.cvtColor(bild, cv2.COLOR_BGR2HSV)
    v_kanal = hsv[:, :, 2]
    
    # durchschnittliche Helligkeit des Bildes berechnen
    durchschnitts_helligkeit = np.mean(v_kanal)
    
    # Je heller das Ausgangsbild desto kleiner der Faktor.
    if durchschnitts_helligkeit > 180:
        adaptiver_faktor = 0.13
    elif durchschnitts_helligkeit > 120:
        adaptiver_faktor = 0.22
    else:
        adaptiver_faktor = 0.38
        
    v_kanal_neu = np.clip(v_kanal.astype(np.float32) * adaptiver_faktor, 0, 255).astype(np.uint8)
    
    hsv[:, :, 2] = v_kanal_neu
    nacht_bild = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return nacht_bild


def simuliere_nebel(bild, intensitaet=0.65):
    """simuliert Nebel"""
    schleier = np.full(bild.shape, 220, dtype=np.uint8) # Heller Grauwert
    nebel_bild = cv2.addWeighted(bild, 1.0 - intensitaet, schleier, intensitaet, 0)
    return nebel_bild


def simuliere_regen(bild):
    """Simuliert realistischen Regen, angepasst an die Bildauflösung."""
    regen_bild = bild.copy()
    h, w, _ = regen_bild.shape
    
    # dynamische Tropenanzahl
    if w < 150:
        anzahl_tropfen = int((w * h) * 0.015) # Max 1.5% der Pixelfläche
    else:
        anzahl_tropfen = 400 # Für größere Frames oder Videos
        
    for _ in range(anzahl_tropfen):
        # Zufällige Startpunkte
        x = np.random.randint(0, w)
        y = np.random.randint(0, h)
        
        max_laenge = max(3, int(h * 0.15))
        länge = np.random.randint(2, max_laenge)
        
        end_x = np.clip(x + np.random.randint(-1, 2), 0, w - 1)
        end_y = np.clip(y + länge, 0, h - 1)
        
        cv2.line(regen_bild, (x, y), (end_x, end_y), (220, 220, 220), 1)
        
    if w > 150:
        regen_bild = cv2.blur(regen_bild, (2, 2))
        
    return regen_bild

# Echtzeit-Verarbeitung
def verarbeite_frame_pipeline(modell, frame, bedingung_name):
    start_zeit = time.time()
    
    ergebnisse = modell(frame, verbose=False, conf=0.80, show_boxes=False)[0]
    
    end_zeit = time.time()
    reaktionszeit_ms = (end_zeit - start_zeit) * 1000
    
    # 1. Bounding Boxes
    for box in ergebnisse.boxes:
        coords = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        
        x1, y1, x2, y2 = map(int, coords)
        klasse = KLASSEN_NAMEN.get(cls_id, f"ID: {cls_id}")
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 1)
        
        label = f"{klasse} ({conf*100:.0f}%)"
        cv2.putText(frame, label, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
            
    cv2.putText(frame, f"Modus: {bedingung_name}", (10, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
    cv2.putText(frame, f"Latency: {reaktionszeit_ms:.1f} ms", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
    cv2.putText(frame, f"FPS: {1000.0 / reaktionszeit_ms if reaktionszeit_ms > 0 else 0:.1f}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
    
    return frame, reaktionszeit_ms

def starte_evaluierungs_pipeline(gewichte_name="yolo_verkehrszeichen_run_B"):
    """Lädt das Modell und testet es unter simulierten Wetterbedingungen für mehrere Datensätze."""
    modell_pfad = os.path.join(RUNS_DIR, gewichte_name, "weights", "best.pt")
    
    if not os.path.exists(modell_pfad):
        if os.path.exists(RUNS_DIR) and os.listdir(RUNS_DIR):
            letzter_run = sorted(os.listdir(RUNS_DIR))[-1]
            modell_pfad = os.path.join(RUNS_DIR, letzter_run, "weights", "best.pt")
        
    modell = YOLO(modell_pfad)
    
    # Definition der Datensätze und ihrer Pfade
    DATENSATZ_PFADE = {
        "gtsrb": os.path.join(PROJEKT_ROOT, "Data", "GTSRB", "Processed", "val", "images"),
        "coco": os.path.join(PROJEKT_ROOT, "Data", "COCO", "Processed", "val", "images"),
        "lisa": os.path.join(PROJEKT_ROOT, "Data", "LISA", "Processed", "val", "images")
    }
    
    for ds_name, valid_images_basis in DATENSATZ_PFADE.items():

        # 15 Bilder pro Datensatz
        test_bilder = [os.path.join(valid_images_basis, f) for f in os.listdir(valid_images_basis) if f.lower().endswith(('.jpg', '.png'))][:15]
        print(f"{letzter_run if 'letzter_run' in locals() else len(test_bilder)} {len(test_bilder)} Testbilder für {ds_name.upper()} geladen.")
        
        for i, bild_pfad in enumerate(test_bilder):
            original_bild = cv2.imread(bild_pfad)
            if original_bild is None:
                continue
                
            print(f"\n--- [{ds_name.upper()}] Benchmark Bild {i+1} ({os.path.basename(bild_pfad)}) ---")
            
            SZENARIEN = {
                "Tag": original_bild.copy(),
                "Nacht": simuliere_nacht_licht(original_bild),
                "Nebel": simuliere_nebel(original_bild),
                "Regen": simuliere_regen(original_bild)
            }
            
            for name, modifiziertes_bild in SZENARIEN.items():
                test_frame = modifiziertes_bild.copy()
                
                prozessiert_frame, latenz = verarbeite_frame_pipeline(modell, test_frame, name)
                print(f" > Szenario: {name:<20} | Reaktionszeit: {latenz:>5.1f} ms | Status: Pipeline OK")
                
                # Ergebnisse visuell speichern 
                ausgabe_ordner = os.path.join(PROJEKT_ROOT, "runs", "wetter_tests")
                os.makedirs(ausgabe_ordner, exist_ok=True)
                datei_name = f"{ds_name}_bild_{i}_{name}.jpg"
                cv2.imwrite(os.path.join(ausgabe_ordner, datei_name), prozessiert_frame)

    print(f"\n Alle Wettertests abgeschlossen! Ergebnisse unter: {os.path.join(PROJEKT_ROOT, 'runs', 'wetter_tests')}")


if __name__ == "__main__":
    starte_evaluierungs_pipeline("yolo_verkehrszeichen_final")