"""
YOLOv8 Vehicle Speed Detector — Version Pro
=============================================
Fonctionnalités complètes :
  ✅ Détection YOLOv8 multi-classes
  ✅ Tracker IoU + lissage temporel
  ✅ Vitesse km/h (pixel ou BEV calibré)
  ✅ Alerte vitesse excessive + flash rouge
  ✅ Export CSV + JSON des détections
  ✅ Calibration BEV interactive
  ✅ Zone ROI cliquable
  ✅ Zone interdite polygonale
  ✅ Trajectoires colorées (trainées visuelles)
  ✅ Compteur ligne virtuelle (crossing line)
  ✅ Détection sens de circulation + alerte mauvais sens
  ✅ Dashboard web Flask en temps réel

Auteur : Mayele

Touches :
  q        → Quitter
  SPACE    → Pause/Reprise
  s        → Screenshot
  r        → Définir ROI (cliquer-glisser)
  b        → Calibration BEV (4 points)
  z        → Zone interdite (clic gauche=point, clic droit=fermer)
  l        → Poser une ligne de comptage (2 clics)
  t        → Activer/désactiver les trainées
  c        → Effacer ROI, zones, lignes
  d        → Démarrer/arrêter le dashboard web (port 5000)
"""

import cv2
import numpy as np
import time
import argparse
import csv
import json
import os
import threading
from collections import defaultdict, deque
from datetime import datetime
from ultralytics import YOLO

# ══════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════
CLASSES_CIBLES = {
    2: ("Car",        (0, 255, 136)),
    3: ("Motorcycle", (0, 170, 255)),
    5: ("Bus",        (255, 200, 0)),
    7: ("Truck",      (255, 120, 0)),
}

CONF_THRESHOLD  = 0.40
IOU_THRESHOLD   = 0.45
MAX_HISTORY     = 25
VITESSE_MAX     = 200
ECHELLE_M_PX    = 0.05
TRAIL_LEN       = 40      # longueur max des trainées (frames)

# BGR
C_GREEN  = (0, 255, 136)
C_RED    = (0, 0, 255)
C_CYAN   = (255, 200, 0)
C_WHITE  = (240, 240, 240)
C_BLACK  = (10, 12, 16)
C_ALERT  = (0, 0, 255)

# Palette de couleurs distinctes pour les trainées (BGR)
TRAIL_PALETTE = [
    (0, 255, 136), (0, 170, 255), (255, 200, 0), (255, 120, 0),
    (200, 0, 255), (0, 255, 255), (255, 0, 150), (0, 200, 100),
    (150, 255, 0), (255, 80, 80),
]


# ══════════════════════════════════════════════════════
#  ÉTAT GLOBAL PARTAGÉ (pour le dashboard Flask)
# ══════════════════════════════════════════════════════
class SharedState:
    """Données temps réel partagées entre le pipeline CV et Flask."""
    def __init__(self):
        self.lock        = threading.Lock()
        self.fps         = 0.0
        self.frame_num   = 0
        self.counts      = {}          # {cls_id: count}
        self.avg_speed   = 0.0
        self.max_speed   = 0.0
        self.violations  = []          # dernières violations
        self.line_counts = {}          # {line_id: {A:n, B:n}}
        self.wrong_way   = []          # dernières alertes sens
        self.vehicles    = []          # liste des véhicules visibles
        self.frame_jpg   = None        # frame JPEG encodée (pour le stream)
        self.session_start = datetime.now().isoformat()

    def update(self, **kwargs):
        with self.lock:
            for k, v in kwargs.items():
                setattr(self, k, v)

    def snapshot(self):
        with self.lock:
            return {
                "fps":         round(self.fps, 1),
                "frame":       self.frame_num,
                "session_start": self.session_start,
                "counts": {
                    "cars":   self.counts.get(2, 0),
                    "motos":  self.counts.get(3, 0),
                    "buses":  self.counts.get(5, 0),
                    "trucks": self.counts.get(7, 0),
                    "total":  sum(self.counts.values()),
                },
                "speed": {
                    "avg": round(self.avg_speed, 1),
                    "max": round(self.max_speed, 1),
                },
                "violations":  self.violations[-20:],
                "line_counts": self.line_counts,
                "wrong_way":   self.wrong_way[-10:],
                "vehicles":    self.vehicles[:30],
            }

shared = SharedState()


# ══════════════════════════════════════════════════════
#  DASHBOARD FLASK
# ══════════════════════════════════════════════════════
def make_flask_app():
    """Crée l'app Flask avec les routes API + stream vidéo."""
    try:
        from flask import Flask, Response, jsonify
    except ImportError:
        return None

    app = Flask(__name__)

    HTML = """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta http-equiv="refresh" content="2">
<title>YOLOv8 Dashboard</title>
<style>
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:#0a0c0f;color:#00ff88;font-family:'Courier New',monospace;padding:16px}
  h1{font-size:1.1rem;letter-spacing:3px;color:#00aaff;margin-bottom:16px;border-bottom:1px solid #1a2a1a;padding-bottom:8px}
  .grid{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:14px}
  .card{background:#0e1117;border:1px solid #1a3a1a;border-radius:6px;padding:12px}
  .card h2{font-size:0.65rem;letter-spacing:2px;color:#555;margin-bottom:10px;text-transform:uppercase}
  .stat{display:flex;justify-content:space-between;margin-bottom:6px;font-size:0.8rem}
  .val{color:#00ff88;font-weight:bold}
  .val.warn{color:#ff4444}
  .val.ok{color:#00ff88}
  table{width:100%;border-collapse:collapse;font-size:0.7rem}
  th{color:#555;text-align:left;padding:4px 6px;border-bottom:1px solid #1a2a1a}
  td{padding:4px 6px;border-bottom:1px solid #0d1510}
  tr:hover td{background:#0d1510}
  .badge{display:inline-block;padding:1px 6px;border-radius:3px;font-size:0.6rem}
  .badge.car{border:1px solid #00ff88;color:#00ff88}
  .badge.truck{border:1px solid #ff7800;color:#ff7800}
  .badge.moto{border:1px solid #00aaff;color:#00aaff}
  .stream{width:100%;border:1px solid #1a3a1a;border-radius:6px;margin-bottom:14px}
  .alert-row{color:#ff4444}
  .wrong-row{color:#ff9900}
</style>
</head>
<body>
<h1>🚗 YOLO v8 · TRAFFIC DASHBOARD</h1>
<img class="stream" src="/video_feed" alt="Stream vidéo">
<div id="data">Chargement...</div>
<script>
async function refresh(){
  try{
    const r=await fetch('/api/stats');
    const d=await r.json();
    document.getElementById('data').innerHTML=renderDash(d);
  }catch(e){}
}
function renderDash(d){
  const c=d.counts;
  const s=d.speed;
  return `
  <div class="grid">
    <div class="card">
      <h2>Compteurs</h2>
      <div class="stat"><span>Total</span><span class="val">${c.total}</span></div>
      <div class="stat"><span>Cars</span><span class="val">${c.cars}</span></div>
      <div class="stat"><span>Trucks</span><span class="val">${c.trucks}</span></div>
      <div class="stat"><span>Motos</span><span class="val">${c.motos}</span></div>
      <div class="stat"><span>Bus</span><span class="val">${c.buses}</span></div>
    </div>
    <div class="card">
      <h2>Vitesses</h2>
      <div class="stat"><span>Moyenne</span><span class="val">${s.avg} km/h</span></div>
      <div class="stat"><span>Max</span><span class="val ${s.max>80?'warn':'ok'}">${s.max} km/h</span></div>
      <div class="stat"><span>FPS</span><span class="val">${d.fps}</span></div>
      <div class="stat"><span>Frame</span><span class="val">${d.frame}</span></div>
    </div>
  </div>
  ${Object.keys(d.line_counts).length?`
  <div class="card" style="margin-bottom:14px">
    <h2>Lignes de comptage</h2>
    <table><tr><th>Ligne</th><th>→ A</th><th>← B</th><th>Total</th></tr>
    ${Object.entries(d.line_counts).map(([id,v])=>`
      <tr><td>#${id}</td><td>${v.A||0}</td><td>${v.B||0}</td><td>${(v.A||0)+(v.B||0)}</td></tr>
    `).join('')}</table>
  </div>`:''}
  ${d.violations.length?`
  <div class="card" style="margin-bottom:14px">
    <h2>⚠ Infractions vitesse</h2>
    <table><tr><th>Heure</th><th>ID</th><th>Classe</th><th>km/h</th></tr>
    ${d.violations.slice(-8).reverse().map(v=>`
      <tr class="alert-row"><td>${v.time?.slice(11,19)||''}</td><td>#${v.track_id}</td><td>${v.class}</td><td>${v.speed_kmh}</td></tr>
    `).join('')}</table>
  </div>`:''}
  ${d.wrong_way.length?`
  <div class="card">
    <h2>⛔ Mauvais sens</h2>
    <table><tr><th>Heure</th><th>ID</th><th>Classe</th><th>Angle</th></tr>
    ${d.wrong_way.slice(-6).reverse().map(v=>`
      <tr class="wrong-row"><td>${v.time?.slice(11,19)||''}</td><td>#${v.track_id}</td><td>${v.class}</td><td>${v.angle}°</td></tr>
    `).join('')}</table>
  </div>`:''}`;
}
setInterval(refresh, 1500);
refresh();
</script>
</body>
</html>"""

    @app.route('/')
    def index():
        return HTML

    @app.route('/api/stats')
    def stats():
        return jsonify(shared.snapshot())

    @app.route('/video_feed')
    def video_feed():
        def gen():
            while True:
                with shared.lock:
                    jpg = shared.frame_jpg
                if jpg is not None:
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
                time.sleep(0.05)
        return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

    return app


# ══════════════════════════════════════════════════════
#  LOGGER
# ══════════════════════════════════════════════════════
class DetectionLogger:
    def __init__(self, out_dir="logs"):
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path  = os.path.join(out_dir, f"detections_{ts}.csv")
        self.json_path = os.path.join(out_dir, f"detections_{ts}.json")
        self.records   = []
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                "timestamp","frame","track_id","class","speed_kmh","conf",
                "x1","y1","x2","y2","in_zone","speed_alert","wrong_way"
            ])
        print(f"[LOG] CSV  → {self.csv_path}")
        print(f"[LOG] JSON → {self.json_path}")

    def log(self, frame_num, tid, cls_name, speed, conf, box,
            in_zone, speed_alert, wrong_way=False):
        ts  = datetime.now().isoformat(timespec="milliseconds")
        x1, y1, x2, y2 = [int(v) for v in box]
        row = dict(timestamp=ts, frame=frame_num, track_id=tid,
                   cls=cls_name, speed_kmh=round(float(speed),1),
                   conf=round(float(conf),3), x1=x1,y1=y1,x2=x2,y2=y2,
                   in_zone=bool(in_zone), speed_alert=bool(speed_alert),
                   wrong_way=bool(wrong_way))
        self.records.append(row)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(list(row.values()))

    def flush(self):
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump({"detections": self.records}, f, indent=2, ensure_ascii=False)


# ══════════════════════════════════════════════════════
#  TRAJECTOIRES (TRAINÉES)
# ══════════════════════════════════════════════════════
class TrailManager:
    """Stocke et dessine les trainées colorées par véhicule."""

    def __init__(self, max_len=TRAIL_LEN):
        self.trails  = {}   # tid → deque of (cx, cy)
        self.max_len = max_len
        self.enabled = True

    def update(self, tid, cx, cy):
        if tid not in self.trails:
            self.trails[tid] = deque(maxlen=self.max_len)
        self.trails[tid].append((int(cx), int(cy)))

    def purge(self, active_ids):
        """Supprime les trainées de véhicules disparus."""
        dead = [tid for tid in self.trails if tid not in active_ids]
        for tid in dead:
            del self.trails[tid]

    def draw(self, frame):
        if not self.enabled:
            return
        for tid, pts in self.trails.items():
            color = TRAIL_PALETTE[tid % len(TRAIL_PALETTE)]
            pts_list = list(pts)
            for i in range(1, len(pts_list)):
                # Opacité croissante vers le bout récent
                alpha = i / len(pts_list)
                thick = max(1, int(alpha * 3))
                c = tuple(int(v * alpha) for v in color)
                cv2.line(frame, pts_list[i-1], pts_list[i], c, thick, cv2.LINE_AA)
            # Point terminal
            if pts_list:
                cv2.circle(frame, pts_list[-1], 3, color, -1)


# ══════════════════════════════════════════════════════
#  LIGNE DE COMPTAGE
# ══════════════════════════════════════════════════════
class CountingLine:
    """
    Ligne virtuelle : compte les véhicules qui la franchissent
    et détecte le sens de passage (A→B ou B→A).
    """

    def __init__(self, line_id, p1, p2):
        self.id      = line_id
        self.p1      = np.array(p1, dtype=float)
        self.p2      = np.array(p2, dtype=float)
        self.count_A = 0   # sens "vers le bas / droite"
        self.count_B = 0   # sens opposé
        self.crossed = {}  # tid → dernier côté

    def _side(self, cx, cy):
        """Renvoie +1 ou -1 selon le côté de la ligne."""
        d = (self.p2 - self.p1)
        n = np.array([-d[1], d[0]])
        v = np.array([cx, cy]) - self.p1
        return 1 if np.dot(n, v) >= 0 else -1

    def check(self, tid, cx, cy):
        """
        Retourne 'A', 'B' si franchissement, None sinon.
        """
        side = self._side(cx, cy)
        prev = self.crossed.get(tid)
        self.crossed[tid] = side
        if prev is not None and prev != side:
            if side == 1:
                self.count_A += 1
                return 'A'
            else:
                self.count_B += 1
                return 'B'
        return None

    def draw(self, frame):
        p1 = tuple(self.p1.astype(int))
        p2 = tuple(self.p2.astype(int))
        cv2.line(frame, p1, p2, (0, 255, 255), 2)
        # Flèches de sens
        mid = ((p1[0]+p2[0])//2, (p1[1]+p2[1])//2)
        cv2.putText(frame,
            f"L{self.id}  A:{self.count_A}  B:{self.count_B}",
            (mid[0]+5, mid[1]-6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,255), 1, cv2.LINE_AA)
        # Points extrémités
        cv2.circle(frame, p1, 5, (0,200,200), -1)
        cv2.circle(frame, p2, 5, (0,200,200), -1)


class LineManager:
    """Gère plusieurs lignes de comptage et leur mode de dessin."""

    def __init__(self):
        self.lines      = []
        self.drawing    = False    # mode placement actif
        self.first_pt   = None    # premier clic

    def start_drawing(self):
        self.drawing  = True
        self.first_pt = None
        print("[LINE] Cliquer le point de départ de la ligne")

    def click(self, x, y):
        if not self.drawing:
            return
        if self.first_pt is None:
            self.first_pt = (x, y)
            print(f"[LINE] Point A : ({x},{y}) — cliquer maintenant le point B")
        else:
            lid = len(self.lines)
            self.lines.append(CountingLine(lid, self.first_pt, (x, y)))
            print(f"[LINE] Ligne #{lid} créée ✓")
            self.drawing  = False
            self.first_pt = None

    def update(self, tid, cx, cy):
        events = []
        for line in self.lines:
            result = line.check(tid, cx, cy)
            if result:
                events.append((line.id, result))
        return events

    def draw(self, frame, cursor=None):
        for line in self.lines:
            line.draw(frame)
        # Ligne en cours de dessin
        if self.drawing and self.first_pt and cursor:
            cv2.line(frame, self.first_pt, cursor, (0,255,255), 1)
            cv2.circle(frame, self.first_pt, 5, (0,200,200), -1)
        if self.drawing:
            msg = "LINE : cliquer point A" if not self.first_pt else "LINE : cliquer point B"
            cv2.putText(frame, msg, (10, frame.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,255,255), 2)

    def clear(self):
        self.lines    = []
        self.drawing  = False
        self.first_pt = None

    def summary(self):
        return {str(l.id): {"A": l.count_A, "B": l.count_B} for l in self.lines}


# ══════════════════════════════════════════════════════
#  DÉTECTION SENS DE CIRCULATION
# ══════════════════════════════════════════════════════
class DirectionGuard:
    """
    Détecte les véhicules roulant dans le mauvais sens.

    Principe : on définit un angle "sens autorisé" (en degrés, 0=droite).
    Si le vecteur de déplacement d'un véhicule s'écarte de plus de
    `tolerance` degrés du sens autorisé (modulo 180° = bidirectionnel),
    une alerte est levée.
    """

    def __init__(self, allowed_angle_deg=0.0, tolerance_deg=45.0,
                 bidirectional=True, min_speed=5.0):
        self.allowed    = np.radians(allowed_angle_deg)
        self.tol        = np.radians(tolerance_deg)
        self.bidir      = bidirectional
        self.min_speed  = min_speed
        self.alerts     = []            # historique
        self.alerted    = set()         # tid déjà alertés (évite spam)
        self.enabled    = False         # désactivé jusqu'à calibration

    def configure(self, allowed_angle_deg, tolerance_deg=45.0,
                  bidirectional=True):
        self.allowed = np.radians(allowed_angle_deg)
        self.tol     = np.radians(tolerance_deg)
        self.bidir   = bidirectional
        self.enabled = True
        print(f"[DIR] Sens autorisé : {allowed_angle_deg}° ±{tolerance_deg}° "
              f"({'bidirectionnel' if bidirectional else 'unidir.'})")

    def check(self, tid, history, speed, cls_name, frame_num):
        """
        history : liste de (mx, my, t)
        Retourne True si mauvais sens.
        """
        if not self.enabled or speed < self.min_speed or len(history) < 4:
            return False

        # Vecteur moyen sur les 4 derniers points
        recent = history[-4:]
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return False

        angle = np.arctan2(dy, dx)

        # Différence angulaire avec le sens autorisé
        diff = abs(angle - self.allowed) % (2 * np.pi)
        if diff > np.pi:
            diff = 2 * np.pi - diff

        # En bidirectionnel, on accepte aussi l'opposé
        if self.bidir:
            diff = min(diff, abs(diff - np.pi))

        wrong = diff > self.tol

        if wrong and tid not in self.alerted:
            self.alerted.add(tid)
            angle_deg = int(np.degrees(angle))
            evt = {
                "frame":    frame_num,
                "track_id": tid,
                "class":    cls_name,
                "angle":    angle_deg,
                "time":     datetime.now().isoformat(timespec="seconds"),
            }
            self.alerts.append(evt)
            print(f"[SENS] ⛔ {cls_name} #{tid} roule à {angle_deg}° "
                  f"(autorisé: {int(np.degrees(self.allowed))}°)")
        elif not wrong:
            self.alerted.discard(tid)

        return wrong


# ══════════════════════════════════════════════════════
#  CALIBRATION BEV
# ══════════════════════════════════════════════════════
class BEVCalibrator:
    def __init__(self, real_w=3.5, real_h=10.0):
        self.src_pts  = []
        self.M        = None
        self.Minv     = None
        self.scale    = 10
        self.real_w   = real_w
        self.real_h   = real_h
        self.active   = False
        self.ready    = False

    def start(self):
        self.src_pts = []
        self.active  = True
        self.ready   = False
        print("[BEV] Cliquer 4 coins (sens horaire depuis haut-gauche)")

    def add_point(self, x, y):
        if not self.active or len(self.src_pts) >= 4:
            return
        self.src_pts.append([x, y])
        print(f"[BEV] {len(self.src_pts)}/4 : ({x},{y})")
        if len(self.src_pts) == 4:
            bw = int(self.real_w * self.scale)
            bh = int(self.real_h * self.scale)
            dst = np.float32([[0,0],[bw,0],[bw,bh],[0,bh]])
            src = np.float32(self.src_pts)
            self.M    = cv2.getPerspectiveTransform(src, dst)
            self.Minv = cv2.getPerspectiveTransform(dst, src)
            self.active = False
            self.ready  = True
            print("[BEV] Calibration OK ✓")

    def transform(self, x, y):
        if not self.ready:
            return x * ECHELLE_M_PX, y * ECHELLE_M_PX
        pt  = np.float32([[[x, y]]])
        res = cv2.perspectiveTransform(pt, self.M)[0][0]
        return res[0] / self.scale, res[1] / self.scale

    def draw(self, frame):
        for i, p in enumerate(self.src_pts):
            cv2.circle(frame, tuple(p), 5, C_CYAN, -1)
            cv2.putText(frame, str(i+1), (p[0]+7, p[1]-7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_CYAN, 1)
        if len(self.src_pts) >= 2:
            for i in range(len(self.src_pts)-1):
                cv2.line(frame, tuple(self.src_pts[i]),
                         tuple(self.src_pts[i+1]), C_CYAN, 1)
        if self.ready:
            pts = np.array(self.src_pts, np.int32).reshape((-1,1,2))
            cv2.polylines(frame, [pts], True, C_CYAN, 2)
            cv2.putText(frame, "BEV OK", tuple(self.src_pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_CYAN, 1)
        if self.active:
            cv2.putText(frame, f"BEV: clic {len(self.src_pts)+1}/4",
                        (10, frame.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_CYAN, 2)


# ══════════════════════════════════════════════════════
#  ZONE INTERDITE
# ══════════════════════════════════════════════════════
class ForbiddenZone:
    def __init__(self):
        self.points = []
        self.active = False
        self.closed = False

    def start(self):
        self.points = []; self.active = True; self.closed = False
        print("[ZONE] Clic gauche=point | Clic droit=fermer")

    def add_point(self, x, y):
        if self.active: self.points.append([x, y])

    def close(self):
        if len(self.points) >= 3:
            self.active = False; self.closed = True
            print("[ZONE] Zone fermée ✓")

    def clear(self):
        self.points = []; self.active = False; self.closed = False

    def contains(self, cx, cy):
        if not self.closed or len(self.points) < 3: return False
        poly = np.array(self.points, np.int32)
        return cv2.pointPolygonTest(poly, (float(cx),float(cy)), False) >= 0

    def draw(self, frame, flash=False):
        if not self.points: return
        pts = np.array(self.points, np.int32).reshape((-1,1,2))
        if self.closed:
            ov = frame.copy()
            cv2.fillPoly(ov, [pts], (0,0,180))
            cv2.addWeighted(ov, 0.55 if flash else 0.30, frame,
                            0.45 if flash else 0.70, 0, frame)
            col = (0,200,255) if flash else C_ALERT
            cv2.polylines(frame, [pts], True, col, 2)
            cx = int(np.mean([p[0] for p in self.points]))
            cy = int(np.mean([p[1] for p in self.points]))
            cv2.putText(frame, "ZONE INTERDITE", (cx-55,cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_WHITE, 2)
        else:
            cv2.polylines(frame, [pts], False, C_ALERT, 2)
            for p in self.points: cv2.circle(frame, tuple(p), 4, C_ALERT, -1)
        if self.active:
            cv2.putText(frame, "ZONE: clic gauche=pt | clic droit=fermer",
                        (10, frame.shape[0]-20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_ALERT, 2)


# ══════════════════════════════════════════════════════
#  ALERTE VITESSE
# ══════════════════════════════════════════════════════
class SpeedAlert:
    def __init__(self, seuil=80.0):
        self.seuil      = seuil
        self.flash      = 0
        self.violations = []

    def check(self, speed, tid, cls_name, frame_num):
        if speed > self.seuil:
            self.flash = 8
            if not self.violations or self.violations[-1]["track_id"] != tid:
                evt = {"frame":frame_num,"track_id":tid,"class":cls_name,
                       "speed_kmh":round(speed,1),
                       "time":datetime.now().isoformat(timespec="seconds")}
                self.violations.append(evt)
                print(f"[ALERTE] {cls_name}#{tid} {speed:.0f}km/h > {self.seuil}km/h")
            return True
        return False

    def apply_flash(self, frame):
        if self.flash > 0:
            ov = frame.copy()
            cv2.rectangle(ov,(0,0),(frame.shape[1],frame.shape[0]),(0,0,200),-1)
            cv2.addWeighted(ov,0.18,frame,0.82,0,frame)
            cv2.rectangle(frame,(0,0),(frame.shape[1],36),(0,0,180),-1)
            cv2.putText(frame,f"VITESSE EXCESSIVE > {self.seuil:.0f} km/h",
                        (10,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,C_WHITE,2)
            self.flash -= 1

    def save(self, path="logs/violations.json"):
        os.makedirs("logs", exist_ok=True)
        with open(path,"w",encoding="utf-8") as f:
            json.dump({"violations":self.violations,"seuil":self.seuil,
                       "total":len(self.violations)},f,indent=2)


# ══════════════════════════════════════════════════════
#  TRACKER
# ══════════════════════════════════════════════════════
class SimpleTracker:
    def __init__(self, iou_min=0.30, max_missing=12):
        self.next_id     = 0
        self.tracks      = {}
        self.iou_min     = iou_min
        self.max_missing = max_missing

    @staticmethod
    def iou(b1, b2):
        xa=max(b1[0],b2[0]); ya=max(b1[1],b2[1])
        xb=min(b1[2],b2[2]); yb=min(b1[3],b2[3])
        inter=max(0,xb-xa)*max(0,yb-ya)
        a1=(b1[2]-b1[0])*(b1[3]-b1[1])
        a2=(b2[2]-b2[0])*(b2[3]-b2[1])
        return inter/(a1+a2-inter+1e-6)

    def update(self, dets, t_now, bev):
        for tid in list(self.tracks):
            self.tracks[tid]['missing'] += 1

        matched = set()
        results = []

        for det in dets:
            x1,y1,x2,y2,cls,conf = det
            box = (x1,y1,x2,y2)
            best_iou, best_id = 0, None
            for tid, t in self.tracks.items():
                if tid in matched: continue
                sc = self.iou(box, t['box'])
                if sc > best_iou: best_iou,best_id = sc,tid

            if best_iou >= self.iou_min and best_id is not None:
                tid = best_id
            else:
                tid = self.next_id; self.next_id += 1
                self.tracks[tid] = {'box':box,'history':[],'missing':0,'speeds':[]}

            t = self.tracks[tid]
            cx = (x1+x2)/2; cy = (y1+y2)/2
            mx, my = bev.transform(cx, cy)
            t['history'].append((mx,my,t_now))
            if len(t['history']) > MAX_HISTORY: t['history'].pop(0)
            t['box'] = box; t['missing'] = 0
            matched.add(tid)

            speed = self._speed(t['history'])
            t['speeds'].append(speed)
            if len(t['speeds']) > MAX_HISTORY: t['speeds'].pop(0)
            avg = float(np.median(t['speeds'])) if t['speeds'] else 0.0

            results.append((*det, tid, avg, cx, cy, t['history']))

        for tid in list(self.tracks):
            if self.tracks[tid]['missing'] > self.max_missing:
                del self.tracks[tid]

        return results

    def _speed(self, hist):
        if len(hist) < 2: return 0.0
        (mx1,my1,t1),(mx2,my2,t2) = hist[-2],hist[-1]
        dt = t2-t1
        if dt < 1e-4: return 0.0
        return min(np.sqrt((mx2-mx1)**2+(my2-my1)**2)/dt*3.6, VITESSE_MAX)


# ══════════════════════════════════════════════════════
#  DESSIN DÉTECTION
# ══════════════════════════════════════════════════════
def draw_box(frame, x1,y1,x2,y2, label, speed, conf, color,
             in_zone, speed_alert, wrong_way):
    x1,y1,x2,y2 = int(x1),int(y1),int(x2),int(y2)
    bgr = (color[2],color[1],color[0])
    if wrong_way:   bgr = (0,165,255)
    if speed_alert: bgr = C_ALERT
    if in_zone:     bgr = (0,50,255)

    cv2.rectangle(frame,(x1,y1),(x2,y2),bgr,2)
    cs,lw = 10,3
    for px,py in [(x1,y1),(x2,y1),(x1,y2),(x2,y2)]:
        dx = cs if px==x1 else -cs; dy = cs if py==y1 else -cs
        cv2.line(frame,(px,py),(px+dx,py),bgr,lw)
        cv2.line(frame,(px,py),(px,py+dy),bgr,lw)

    flags = ("⚠" if speed_alert else "") + ("⛔" if wrong_way else "") + ("❌" if in_zone else "")
    txt   = f"{label} {int(speed)}km/h {flags}".strip()
    (tw,th),_ = cv2.getTextSize(txt,cv2.FONT_HERSHEY_SIMPLEX,0.50,1)
    lx,ly = max(x1,0), max(y1-20,0)
    cv2.rectangle(frame,(lx,ly),(lx+tw+6,ly+th+4),bgr,-1)
    cv2.putText(frame,txt,(lx+3,ly+th+1),cv2.FONT_HERSHEY_SIMPLEX,0.50,(0,0,0),1,cv2.LINE_AA)

    bw = x2-x1; ratio=min(speed/130,1.0)
    bc = C_ALERT if ratio>.7 else (0,200,255) if ratio>.4 else bgr
    cv2.rectangle(frame,(x1,y2+2),(x2,y2+4),(40,40,40),-1)
    cv2.rectangle(frame,(x1,y2+2),(x1+int(bw*ratio),y2+4),bc,-1)
    cv2.putText(frame,f"{conf:.2f}",(x1,y1-4),cv2.FONT_HERSHEY_SIMPLEX,0.33,bgr,1,cv2.LINE_AA)


# ══════════════════════════════════════════════════════
#  HUD
# ══════════════════════════════════════════════════════
def draw_hud(frame, fps, counts, avg_speed, max_speed, frame_num,
             alert, bev, roi, paused, trails_on, dir_guard,
             line_mgr, dash_running):
    H, W = frame.shape[:2]
    ov = frame.copy()
    cv2.rectangle(ov,(6,6),(238,230),C_BLACK,-1)
    cv2.addWeighted(ov,0.78,frame,0.22,0,frame)
    cv2.rectangle(frame,(6,6),(238,230),C_GREEN,1)

    bev_s  = "OK✓" if bev.ready else ("CAL..." if bev.active else "NON CAL")
    roi_s  = f"{roi[0]},{roi[1]}→{roi[2]},{roi[3]}" if roi else "OFF"
    dash_s = "ON:5000" if dash_running else "OFF"
    lines  = [
        ("YOLOv8  SPEED DETECTOR", (0,200,255), 0.45, 2),
        (f"FRAME  : {frame_num}",  C_GREEN, 0.37, 1),
        (f"FPS    : {fps:.1f}",    C_GREEN, 0.37, 1),
        (f"CARS   : {counts.get(2,0)}", C_GREEN,   0.37,1),
        (f"TRUCKS : {counts.get(7,0)}", (0,120,255),0.37,1),
        (f"MOTO   : {counts.get(3,0)}", (255,170,0),0.37,1),
        (f"AVG    : {avg_speed:.0f} km/h", C_GREEN, 0.37,1),
        (f"MAX    : {max_speed:.0f} km/h",
         C_ALERT if max_speed>alert.seuil else C_GREEN, 0.37,1),
        (f"INFRAC : {len(alert.violations)}",
         C_ALERT if alert.violations else C_GREEN, 0.37,1),
        (f"W.WAY  : {len(dir_guard.alerts)}",
         (0,165,255) if dir_guard.alerts else C_GREEN, 0.37,1),
        (f"BEV:{bev_s} ROI:{roi_s}", (160,160,160), 0.32,1),
        (f"TRAIL:{['OFF','ON'][trails_on]}  DASH:{dash_s}", (160,160,160), 0.32,1),
        (f"DIR:{['OFF','ON'][dir_guard.enabled]}", (160,160,160), 0.32,1),
    ]
    for i,(txt,col,sc,th) in enumerate(lines):
        cv2.putText(frame,txt,(13,26+i*16),cv2.FONT_HERSHEY_SIMPLEX,sc,col,th,cv2.LINE_AA)

    # LIVE / PAUSE
    if paused:
        cv2.rectangle(frame,(W-88,6),(W-6,26),(0,140,255),-1)
        cv2.putText(frame,"PAUSE",(W-78,20),cv2.FONT_HERSHEY_SIMPLEX,0.48,C_WHITE,1)
    else:
        cv2.circle(frame,(W-18,15),6,C_ALERT,-1)
        cv2.putText(frame,"LIVE",(W-58,20),cv2.FONT_HERSHEY_SIMPLEX,0.42,C_ALERT,1)

    help_txt="q=Quit s=Snap r=ROI b=BEV z=Zone l=Line t=Trail d=Dash dir=angle c=Clear SPC=Pause"
    cv2.putText(frame,help_txt,(8,H-6),cv2.FONT_HERSHEY_SIMPLEX,0.28,(100,100,100),1,cv2.LINE_AA)


# ══════════════════════════════════════════════════════
#  SOURIS
# ══════════════════════════════════════════════════════
class MouseHandler:
    def __init__(self, bev, zone, line_mgr):
        self.bev      = bev
        self.zone     = zone
        self.line_mgr = line_mgr
        self.roi_mode = False
        self.roi_start= None
        self.roi_rect = None
        self.drawing_roi = False
        self.cursor   = None

    def callback(self, event, x, y, flags, param):
        self.cursor = (x, y)
        if self.bev.active:
            if event == cv2.EVENT_LBUTTONDOWN: self.bev.add_point(x,y)
            return
        if self.zone.active:
            if event == cv2.EVENT_LBUTTONDOWN: self.zone.add_point(x,y)
            elif event == cv2.EVENT_RBUTTONDOWN: self.zone.close()
            return
        if self.line_mgr.drawing:
            if event == cv2.EVENT_LBUTTONDOWN: self.line_mgr.click(x,y)
            return
        if self.roi_mode:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.roi_start = (x,y); self.drawing_roi=True; self.roi_rect=None
            elif event == cv2.EVENT_MOUSEMOVE and self.drawing_roi:
                self.roi_rect = (min(self.roi_start[0],x),min(self.roi_start[1],y),
                                 max(self.roi_start[0],x),max(self.roi_start[1],y))
            elif event == cv2.EVENT_LBUTTONUP and self.drawing_roi:
                self.drawing_roi=False; self.roi_mode=False
                print(f"[ROI] {self.roi_rect}")


# ══════════════════════════════════════════════════════
#  PIPELINE PRINCIPAL
# ══════════════════════════════════════════════════════
def run(source, model_path, show, save_path, seuil,
        real_w, real_h, log_every, allowed_angle, tolerance, bidir):

    print(f"\n[INFO] Modèle : {model_path}")
    model    = YOLO(model_path)
    tracker  = SimpleTracker()
    bev      = BEVCalibrator(real_w, real_h)
    zone     = ForbiddenZone()
    alert    = SpeedAlert(seuil)
    logger   = DetectionLogger()
    trails   = TrailManager()
    line_mgr = LineManager()
    dir_guard= DirectionGuard(allowed_angle, tolerance, bidir)
    mouse    = MouseHandler(bev, zone, line_mgr)
    flask_app= make_flask_app()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Source inaccessible : {source}")

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30

    writer = None
    if save_path:
        writer = cv2.VideoWriter(save_path,
                    cv2.VideoWriter_fourcc(*'mp4v'), fps_src, (W,H))

    if show:
        cv2.namedWindow("YOLOv8 Speed Detector", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("YOLOv8 Speed Detector", mouse.callback)

    frame_num    = 0
    fps_disp     = 0.0
    t_prev       = time.time()
    paused       = False
    dash_running = False
    frame        = None

    print(f"[INFO] {W}×{H} | seuil={seuil}km/h")
    print("[INFO] Touches: q=Quitter SPACE=Pause s=Screenshot r=ROI b=BEV")
    print("[INFO]          z=Zone l=Ligne t=Trainées d=Dashboard dir=SensAuto c=Effacer\n")

    while True:
        if not paused:
            ret, frame_orig = cap.read()
            if not ret:
                print("[INFO] Fin vidéo.")
                break
            frame_num += 1
            t_now = time.time()
            fps_disp = 0.9*fps_disp + 0.1*(1/max(t_now-t_prev,1e-6))
            t_prev = t_now
            frame = frame_orig.copy()

            # ── Trainées dessinées EN PREMIER (sous les boxes) ──
            trails.draw(frame)

            # ── ROI ──
            roi = mouse.roi_rect
            if roi:
                rx1,ry1,rx2,ry2 = roi
                roi_frame = frame_orig[ry1:ry2, rx1:rx2]
                cv2.rectangle(frame,(rx1,ry1),(rx2,ry2),(255,255,0),2)
                cv2.putText(frame,"ROI",(rx1+4,ry1+14),
                            cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,0),1)
            else:
                roi_frame = frame_orig
            ox,oy = (roi[0],roi[1]) if roi else (0,0)

            # ── Inférence ──
            results = model(roi_frame,
                classes=list(CLASSES_CIBLES.keys()),
                conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                verbose=False)[0]

            dets = []
            for box in results.boxes:
                x1,y1,x2,y2 = box.xyxy[0].tolist()
                dets.append((x1+ox,y1+oy,x2+ox,y2+oy,
                             int(box.cls[0]),float(box.conf[0])))

            tracked = tracker.update(dets, t_now, bev)
            active_ids = set()
            counts     = defaultdict(int)
            speeds     = []
            zone_flash = False
            vehicles_snap = []

            for x1,y1,x2,y2,cls,conf,tid,speed,cx,cy,hist in tracked:
                label, color = CLASSES_CIBLES[cls]
                active_ids.add(tid)
                trails.update(tid, cx, cy)

                in_zone    = zone.contains(cx,cy)
                speed_al   = alert.check(speed,tid,label,frame_num)
                wrong_way  = dir_guard.check(tid,hist,speed,label,frame_num)

                if in_zone: zone_flash = True

                # Lignes de comptage
                for lid, direction in line_mgr.update(tid, cx, cy):
                    print(f"[LINE] L{lid} franchi sens {direction} par {label}#{tid}")

                draw_box(frame,x1,y1,x2,y2,label,speed,conf,color,
                         in_zone,speed_al,wrong_way)

                counts[cls] += 1
                speeds.append(speed)

                if frame_num % log_every == 0:
                    logger.log(frame_num,tid,label,speed,conf,
                               (x1,y1,x2,y2),in_zone,speed_al,wrong_way)

                vehicles_snap.append({
                    "id":tid,"class":label,
                    "speed":round(speed,1),"conf":round(conf,2),
                    "wrong_way":wrong_way,"in_zone":in_zone
                })

            trails.purge(active_ids)

            # ── Zones & lignes ──
            zone.draw(frame, flash=zone_flash)
            line_mgr.draw(frame, cursor=mouse.cursor)
            bev.draw(frame)

            if mouse.drawing_roi and mouse.roi_rect:
                r = mouse.roi_rect
                cv2.rectangle(frame,(r[0],r[1]),(r[2],r[3]),(255,255,0),1)

            avg_speed = float(np.mean(speeds))  if speeds else 0.0
            max_speed = float(np.max(speeds))   if speeds else 0.0

            alert.apply_flash(frame)

            draw_hud(frame,fps_disp,counts,avg_speed,max_speed,
                     frame_num,alert,bev,roi,paused,trails.enabled,
                     dir_guard,line_mgr,dash_running)

            if frame_num % 300 == 0:
                logger.flush()

            # ── Mise à jour état partagé Flask ──
            shared.update(
                fps=fps_disp, frame_num=frame_num,
                counts=dict(counts), avg_speed=avg_speed,
                max_speed=max_speed, violations=alert.violations,
                line_counts=line_mgr.summary(),
                wrong_way=dir_guard.alerts,
                vehicles=vehicles_snap,
            )
            if dash_running:
                _, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY,60])
                with shared.lock:
                    shared.frame_jpg = jpg.tobytes()

            if writer:
                writer.write(frame)

        # ── Affichage + clavier ──
        if show and frame is not None:
            cv2.imshow("YOLOv8 Speed Detector", frame)
            key = cv2.waitKey(1 if not paused else 50) & 0xFF

            if   key == ord('q'): break
            elif key == ord(' '): paused = not paused; print(f"[INFO] {'PAUSE' if paused else 'REPRISE'}")
            elif key == ord('s'):
                fn = f"screenshot_{frame_num}.jpg"
                cv2.imwrite(fn, frame); print(f"[INFO] Screenshot → {fn}")
            elif key == ord('r'):
                mouse.roi_mode=True; mouse.roi_start=None; mouse.roi_rect=None
                print("[ROI] Cliquer-glisser")
            elif key == ord('b'): bev.start()
            elif key == ord('z'): zone.start()
            elif key == ord('l'): line_mgr.start_drawing()
            elif key == ord('t'):
                trails.enabled = not trails.enabled
                print(f"[TRAIL] {'ON' if trails.enabled else 'OFF'}")
            elif key == ord('c'):
                mouse.roi_rect=None; zone.clear(); line_mgr.clear()
                print("[INFO] ROI/Zone/Lignes effacés")
            elif key == ord('d'):
                if flask_app and not dash_running:
                    t = threading.Thread(target=lambda: flask_app.run(
                        host='0.0.0.0', port=5000, debug=False, use_reloader=False
                    ), daemon=True)
                    t.start()
                    dash_running = True
                    print("[DASH] Dashboard → http://localhost:5000")
                elif dash_running:
                    print("[DASH] Déjà actif sur :5000")
                else:
                    print("[DASH] Flask non installé (pip install flask)")
            elif key == ord('a'):
                # 'a' → configurer sens autorisé via input console (non bloquant ici)
                print("[DIR] Entrer l'angle autorisé dans le terminal (ex: 90 pour vertical)")
                try:
                    ang = float(input("  Angle (degrés) : "))
                    tol = float(input("  Tolérance (degrés, défaut 45) : ") or "45")
                    bid = input("  Bidirectionnel ? (o/n, défaut o) : ").strip().lower() != 'n'
                    dir_guard.configure(ang, tol, bid)
                except Exception as e:
                    print(f"[DIR] Erreur : {e}")

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()

    logger.flush()
    alert.save()
    print("\n[INFO] Session terminée.")
    print(f"[LOG]  CSV        → {logger.csv_path}")
    print(f"[LOG]  JSON       → {logger.json_path}")
    print(f"[INFO] Violations : {len(alert.violations)}")
    print(f"[INFO] Mauvais sens: {len(dir_guard.alerts)}")


# ══════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="YOLOv8 Speed Detector — Version Pro")
    p.add_argument("--source",    default=0)
    p.add_argument("--model",     default="yolov8n.pt")
    p.add_argument("--no-show",   action="store_true")
    p.add_argument("--save",      default=None)
    p.add_argument("--seuil",     type=float, default=80.0,  help="Seuil alerte km/h")
    p.add_argument("--bev-w",     type=float, default=3.5,   help="Largeur zone BEV (m)")
    p.add_argument("--bev-h",     type=float, default=10.0,  help="Hauteur zone BEV (m)")
    p.add_argument("--log-every", type=int,   default=5,     help="Logger 1 frame sur N")
    p.add_argument("--dir-angle", type=float, default=0.0,   help="Sens autorisé (degrés)")
    p.add_argument("--dir-tol",   type=float, default=45.0,  help="Tolérance sens (degrés)")
    p.add_argument("--no-bidir",  action="store_true",       help="Sens unique (pas bidirectionnel)")
    args = p.parse_args()

    source = int(args.source) if str(args.source).isdigit() else args.source
    run(
        source       = source,
        model_path   = args.model,
        show         = not args.no_show,
        save_path    = args.save,
        seuil        = args.seuil,
        real_w       = args.bev_w,
        real_h       = args.bev_h,
        log_every    = args.log_every,
        allowed_angle= args.dir_angle,
        tolerance    = args.dir_tol,
        bidir        = not args.no_bidir,
    )
