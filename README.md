# 👁️🚗 Oeil-Routier Vehicule Speed Detector — Version Pro

Système de surveillance trafic en temps réel basé sur YOLOv8 et OpenCV. Détecte et suit les véhicules (voitures, camions, motos, bus), estime leur vitesse en km/h via transformation de perspective (BEV), génère des alertes en cas de vitesse excessive ou de mauvais sens de circulation, et expose un dashboard web Flask en temps réel. Inclut un système de logs CSV/JSON, des zones interdites polygonales, des lignes de comptage virtuelles et des trajectoires visuelles colorées.

---

## 📁 Structure

```
yolo_speed_detector/
├── detector.py        ← Script principal (~1100 lignes)
├── requirements.txt   ← Dépendances Python
├── README.md          ← Ce fichier
└── logs/              ← Créé automatiquement
    ├── detections_YYYYMMDD_HHMMSS.csv
    ├── detections_YYYYMMDD_HHMMSS.json
    └── violations.json
```

---

## ⚙️ Installation

```bash
python -m venv venv
# Windows :  venv\Scripts\activate
# Linux/Mac: source venv/bin/activate

pip install -r requirements.txt
```

> Le modèle `yolov8n.pt` (~6 Mo) est téléchargé **automatiquement** au premier lancement.

---

## 🚀 Lancement rapide

```bash
# Webcam
python detector.py

# Fichier vidéo + sauvegarde
python detector.py --source video.mp4 --save output.mp4

# Toutes les options
python detector.py \
  --source video.mp4 \
  --model yolov8s.pt \
  --seuil 70 \
  --save output.mp4 \
  --bev-w 3.5 --bev-h 10.0 \
  --log-every 3 \
  --dir-angle 90 --dir-tol 40
```

---

## 🎮 Touches clavier

| Touche  | Action |
|---------|--------|
| `q`     | Quitter |
| `SPACE` | Pause / Reprise |
| `s`     | Screenshot |
| `r`     | Définir ROI (cliquer-glisser) |
| `b`     | Calibration BEV (4 points) |
| `z`     | Zone interdite (clic gauche=point, clic droit=fermer) |
| `l`     | Poser une ligne de comptage (2 clics) |
| `t`     | Activer/désactiver les trainées visuelles |
| `d`     | Démarrer le dashboard Flask sur http://localhost:5000 |
| `a`     | Configurer le sens de circulation autorisé |
| `c`     | Effacer ROI, zones, lignes |

---

## ✨ Fonctionnalités

### 🎨 Trajectoires colorées (trainées visuelles)
- Chaque véhicule laisse une **trainée de couleur unique**
- L'opacité s'estompe progressivement vers l'arrière
- Longueur configurable (`TRAIL_LEN` dans le code)
- Activable/désactivable avec `t`

### 📏 Compteur de ligne virtuelle
- Appuie sur `l` puis clique **2 points** pour placer une ligne
- Compte les passages dans les **deux sens (A et B)**
- Plusieurs lignes simultanées possibles
- Totaux visibles dans le HUD et le dashboard

### ⛔ Détection sens de circulation
- Appuie sur `a` pour définir l'angle autorisé (ex: `90` = vertical)
- Alerte si un véhicule dépasse la tolérance angulaire
- La boîte du véhicule devient **orange**
- Log dans `logs/violations.json` et dans le dashboard
- Mode bidirectionnel ou unidir configurable

```bash
# Route verticale, tolérance ±40°, bidirectionnel
python detector.py --dir-angle 90 --dir-tol 40

# Sens unique strict
python detector.py --dir-angle 0 --dir-tol 30 --no-bidir
```

### 🌐 Dashboard web Flask
1. Lance le détecteur normalement
2. Appuie sur `d` → le dashboard démarre sur **http://localhost:5000**
3. Ouvre ton navigateur → statistiques en temps réel toutes les 1.5s
4. Stream vidéo annoté intégré dans la page

Le dashboard affiche :
- Compteurs par classe (Cars / Trucks / Motos / Bus)
- Vitesse moyenne et maximale
- FPS et numéro de frame
- Tableau des infractions vitesse
- Compteurs des lignes virtuelles
- Alertes mauvais sens

---

## 🔧 Arguments complets

| Argument       | Défaut    | Description |
|----------------|-----------|-------------|
| `--source`     | `0`       | Webcam / fichier / RTSP |
| `--model`      | `yolov8n` | Modèle YOLO |
| `--seuil`      | `80`      | Seuil alerte km/h |
| `--save`       | *(aucun)* | Vidéo annotée de sortie |
| `--no-show`    | *(off)*   | Mode headless |
| `--bev-w`      | `3.5`     | Largeur zone BEV (m) |
| `--bev-h`      | `10.0`    | Hauteur zone BEV (m) |
| `--log-every`  | `5`       | Logger 1 frame sur N |
| `--dir-angle`  | `0`       | Angle sens autorisé (degrés) |
| `--dir-tol`    | `45`      | Tolérance angulaire (degrés) |
| `--no-bidir`   | *(off)*   | Sens unique (pas bidirectionnel) |

---

## 📐 Calibration BEV

1. Repère un rectangle **réel et connu** dans l'image (voie, passage piéton…)
2. Appuie sur `b` et clique les **4 coins dans le sens horaire**
3. Renseigne les vraies dimensions avec `--bev-w` et `--bev-h`

```
1 ──── 2
|      |
4 ──── 3
```

---

## 📋 Format des logs

### CSV
```
timestamp,frame,track_id,class,speed_kmh,conf,x1,y1,x2,y2,in_zone,speed_alert,wrong_way
2024-01-15T14:32:01.123,150,3,Car,47.2,0.87,230,310,340,420,False,False,False
```

### violations.json
```json
{
  "violations": [
    {"frame": 200, "track_id": 5, "class": "Car",
     "speed_kmh": 95.3, "time": "2024-01-15T14:32:10"}
  ],
  "seuil": 80,
  "total": 1
}
```

---

## 💻 Performance

| Modèle     | CPU      | GPU CUDA |
|------------|----------|----------|
| yolov8n    | ~10 fps  | ~60 fps  |
| yolov8s    | ~6 fps   | ~40 fps  |
| yolov8m    | ~3 fps   | ~25 fps  |

---

## 🛠️ Dépannage

```bash
# Pas de GPU → utiliser le nano
python detector.py --model yolov8n.pt

# Serveur sans GUI
pip install opencv-python-headless
python detector.py --no-show --save output.mp4

# GPU CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
