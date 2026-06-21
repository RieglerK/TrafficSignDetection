import os
import json
import pandas as pd
import cv2

# dynamischer Pfad ausgehend vom Ordner
PROJEKT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJEKT_ROOT, "Data")

# Definition der Zielordner für die Aufbereitung
DATASETS = {
    "GTSRB": {
        "raw": os.path.join(DATA_DIR, "GTSRB", "_Raw"),
        "processed": os.path.join(DATA_DIR, "GTSRB", "Processed")
    },
    "LISA": {
        "raw": os.path.join(DATA_DIR, "LISA", "_Raw"),
        "processed": os.path.join(DATA_DIR, "LISA", "Processed")
    },
    "COCO": {
        "raw": os.path.join(DATA_DIR, "COCO", "_Raw"),
        "processed": os.path.join(DATA_DIR, "COCO", "Processed")
    }
}

# Zielklassen
KLASSEN_MAPPING = {
    "stoppschild": 0,
    "vorfahrt_gewaehren": 1,
    "geschwindigkeitsbegrenzung": 2,
    "gefahrenzeichen": 3
}


def erstelle_yolo_ordnerstruktur(ziel_ordner):
    """Legt die Standard-Ordner für das YOLO-Training an."""
    for ordner_typ in ["train", "val"]:
        os.makedirs(os.path.join(ziel_ordner, ordner_typ, "images"), exist_ok=True)
        os.makedirs(os.path.join(ziel_ordner, ordner_typ, "labels"), exist_ok=True)


def speichere_yolo_daten(bild_quelle, ziel_basis, split, dateiname, klasse_id, x_mitte, y_mitte, b_breite, b_hoehe):
    """Konvertiert das Bild nach JPG, kopiert es und schreibt das Label."""
    ziel_bild_pfad = os.path.join(ziel_basis, split, "images", f"{dateiname}.jpg")
    ziel_label_pfad = os.path.join(ziel_basis, split, "labels", f"{dateiname}.txt")
    
    if not os.path.exists(ziel_bild_pfad):
        bild = cv2.imread(bild_quelle)
        if bild is None:
            return False
        cv2.imwrite(ziel_bild_pfad, bild)
        
    with open(ziel_label_pfad, "a") as datei:
        datei.write(f"{klasse_id} {x_mitte:.6f} {y_mitte:.6f} {b_breite:.6f} {b_hoehe:.6f}\n")
    return True


# 1. GTSRB = Deutscher Datensatz
def verarbeite_gtsrb():
    print("\n Starte Verarbeitung von GTSRB...")
    raw_pfad = DATASETS["GTSRB"]["raw"]
    proc_pfad = DATASETS["GTSRB"]["processed"]
    erstelle_yolo_ordnerstruktur(proc_pfad)
    
    gtsrb_klassen = {
        14: "stoppschild",
        13: "vorfahrt_gewaehren",
        0: "geschwindigkeitsbegrenzung", 1: "geschwindigkeitsbegrenzung", 
        2: "geschwindigkeitsbegrenzung", 3: "geschwindigkeitsbegrenzung", 
        4: "geschwindigkeitsbegrenzung", 5: "geschwindigkeitsbegrenzung", 
        7: "geschwindigkeitsbegrenzung", 8: "geschwindigkeitsbegrenzung",
        11: "gefahrenzeichen", 18: "gefahrenzeichen", 19: "gefahrenzeichen", 
        20: "gefahrenzeichen", 21: "gefahrenzeichen"
    }
    
    erfolgreich_kopiert = 0
    
    for ordner_name in os.listdir(raw_pfad):
        ordner_pfad = os.path.join(raw_pfad, ordner_name)
        if not os.path.isdir(ordner_pfad):
            continue
            
        csv_dateien = [f for f in os.listdir(ordner_pfad) if f.lower().endswith(".csv")]
        if not csv_dateien:
            continue
            
        csv_pfad = os.path.join(ordner_pfad, csv_dateien[0])
        
        try:
            tabelle = pd.read_csv(csv_pfad, sep=None, engine="python")
        except Exception:
            continue
            
        for _, zeile in tabelle.iterrows():
            werte = zeile.values
            if len(werte) < 8:
                werte = str(werte[0]).split(';')
                if len(werte) < 8:
                    werte = str(zeile.values[0]).split('\t')
                    if len(werte) < 8:
                        continue
            
            try:
                dateiname_original = str(werte[0]).strip()
                breite = float(werte[1])
                hoehe = float(werte[2])
                x1 = float(werte[3])
                y1 = float(werte[4])
                x2 = float(werte[5])
                y2 = float(werte[6])
                gtsrb_id = int(float(werte[7]))
            except (ValueError, IndexError):
                continue
                
            if gtsrb_id not in gtsrb_klassen:
                continue
                
            ziel_klasse = gtsrb_klassen[gtsrb_id]
            global_id = KLASSEN_MAPPING[ziel_klasse]
            
            bild_quelle = os.path.join(ordner_pfad, dateiname_original)
            
            # YOLO Koordinaten berechnen
            x_mitte = ((x1 + x2) / 2.0) / breite
            y_mitte = ((y1 + y2) / 2.0) / hoehe
            b_breite = (x2 - x1) / breite
            b_hoehe = (y2 - y1) / hoehe
            
            track_id = int(dateiname_original.split("_")[0])
            split = "val" if track_id % 5 == 0 else "train"
            neuer_name = f"gtsrb_o{ordner_name}_{dateiname_original.split('.')[0]}"
            
            if speichere_yolo_daten(bild_quelle, proc_pfad, split, neuer_name, global_id, x_mitte, y_mitte, b_breite, b_hoehe):
                erfolgreich_kopiert += 1
                
    print(f"GTSRB abgeschlossen. {erfolgreich_kopiert} Schilder konvertiert.")
    
   
# 2. LISA = USA Datensatz
def verarbeite_lisa():
    print("\n Starte Verarbeitung von LISA...")
    raw_pfad = DATASETS["LISA"]["raw"]
    proc_pfad = DATASETS["LISA"]["processed"]
    erstelle_yolo_ordnerstruktur(proc_pfad)
    
    lisa_klassen = {
        "stop": "stoppschild", 
        "yield": "vorfahrt_gewaehren",
        "speedLimit25": "geschwindigkeitsbegrenzung", 
        "speedLimit35": "geschwindigkeitsbegrenzung", 
        "speedLimit45": "geschwindigkeitsbegrenzung", 
        "pedestrianCrossing": "gefahrenzeichen", 
        "signalAhead": "gefahrenzeichen"
    }
    
    csv_pfad = os.path.join(raw_pfad, "allAnnotations.csv")
    if not os.path.exists(csv_pfad):
        for root, _, dateien in os.walk(raw_pfad):
            if "allAnnotations.csv" in dateien:
                csv_pfad = os.path.join(root, "allAnnotations.csv")
                break
        
    tabelle = pd.read_csv(csv_pfad, sep=";")
    
    erfolgreich_kopiert = 0
    
    for index, zeile in tabelle.iterrows():
        werte = zeile.values
        if len(werte) < 6:
            continue
            
        try:
            relativer_pfad_csv = str(werte[0]).strip().replace("/", os.sep)
            lisa_tag = str(werte[1]).strip()
            x1 = float(werte[2])
            y1 = float(werte[3])
            x2 = float(werte[4])
            y2 = float(werte[5])
        except (ValueError, IndexError):
            continue
            
        if lisa_tag not in lisa_klassen:
            continue
            
        ziel_klasse = lisa_klassen[lisa_tag]
        global_id = KLASSEN_MAPPING[ziel_klasse]
        
        bild_basis_name = os.path.basename(relativer_pfad_csv)
        
        pfad_optionen = [
            os.path.join(raw_pfad, relativer_pfad_csv),
            os.path.join(os.path.dirname(csv_pfad), relativer_pfad_csv),
            os.path.join(os.path.dirname(csv_pfad), bild_basis_name)
        ]
        
        bild_quelle = None
        for opt in pfad_optionen:
            if os.path.exists(opt):
                bild_quelle = opt
                break
                
        if not bild_quelle:
            continue
            
        bild = cv2.imread(bild_quelle)
        if bild is None:
            continue
        hoehe, breite, _ = bild.shape
        
        x_mitte = ((x1 + x2) / 2.0) / breite
        y_mitte = ((y1 + y2) / 2.0) / hoehe
        b_breite = (x2 - x1) / breite
        b_hoehe = (y2 - y1) / hoehe
        
        split = "val" if index % 5 == 0 else "train"
        neuer_name = f"lisa_z{index}_{os.path.splitext(bild_basis_name)[0]}"
        
        if speichere_yolo_daten(bild_quelle, proc_pfad, split, neuer_name, global_id, x_mitte, y_mitte, b_breite, b_hoehe):
            erfolgreich_kopiert += 1
            
    print(f"LISA abgeschlossen. {erfolgreich_kopiert} Schilder konvertiert.")

# 3. COCO = globaler Datensatz
def verarbeite_coco():
    print("\n Starte Verarbeitung von COCO...")
    raw_pfad = DATASETS["COCO"]["raw"]
    proc_pfad = DATASETS["COCO"]["processed"]
    erstelle_yolo_ordnerstruktur(proc_pfad)
    
    coco_klassen = {13: "stoppschild"}
    
    json_dateien = [f for f in os.listdir(raw_pfad) if f.endswith(".json")]
    erfolgreich_kopiert = 0
    
    for json_name in json_dateien:
        # Bestimme den Split direkt aus dem Dateinamen
        split = "train" if "train" in json_name else "val"
        json_pfad = os.path.join(raw_pfad, json_name)
        
        with open(json_pfad, "r") as datei:
            coco_daten = json.load(datei)
            
        bilder_suche = {b["id"]: b for b in coco_daten["images"]}
        
        for ann in coco_daten["annotations"]:
            cat_id = ann["category_id"]
            if cat_id not in coco_klassen:
                continue
                
            ziel_klasse = coco_klassen[cat_id]
            global_id = KLASSEN_MAPPING[ziel_klasse]
            
            img_id = ann["image_id"]
            if img_id not in bilder_suche:
                continue
                
            bild_info = bilder_suche[img_id]
            bild_name = bild_info["file_name"]
            
            bild_quelle = os.path.join(raw_pfad, "coco", bild_name)
            if not os.path.exists(bild_quelle):
                bild_quelle = os.path.join(raw_pfad, bild_name)
                if not os.path.exists(bild_quelle):
                    continue
            
            bbox = ann["bbox"]
            x_min, y_min = bbox[0], bbox[1]
            box_b, box_h = bbox[2], bbox[3]
            
            img_b, img_h = bild_info["width"], bild_info["height"]
            
            x_mitte = (x_min + (box_b / 2.0)) / img_b
            y_mitte = (y_min + (box_h / 2.0)) / img_h
            b_breite = box_b / img_b
            b_hoehe = box_h / img_h
            
            neuer_name = f"coco_{bild_name.split('.')[0]}"
            
            if speichere_yolo_daten(bild_quelle, proc_pfad, split, neuer_name, global_id, x_mitte, y_mitte, b_breite, b_hoehe):
                erfolgreich_kopiert += 1
                
    print(f"COCO abgeschlossen. {erfolgreich_kopiert} Schilder konvertiert.")


# start skript
if __name__ == "__main__":
    print("start prepare_data.py ")
    verarbeite_gtsrb()
    verarbeite_lisa()
    verarbeite_coco()
    print("\n Finished! Alle Zielklassen wurden extrahiert und zu YOLO-Strukturen geändert !")