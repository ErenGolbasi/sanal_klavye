"""
El Hareketiyle Sanal Klavye
Python 3.11 | OpenCV + MediaPipe 0.10+ (Tasks API) | Windows

Model dosyasi gerekli:
  hand_landmarker.task  ->  bu scriptle AYNI klasorde olmali
  Indirme linki (tarayiciya yapistir):
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
"""

import cv2
import numpy as np
import time
import math
import os
import sys

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ── TEMA ──────────────────────────────────────────────────────────────────────
BLUE_DARK   = (160,  30, 0)
BLUE_MID    = (200,  60, 10)
BLUE_LIGHT  = (230, 100, 40)
BLUE_BRIGHT = (255, 120, 10)
TEXT_COLOR  = (255, 255, 255)
PANEL_BG    = ( 160,  10,  0)
KEY_ALPHA   = 0.75

ROWS = [
    ['1','2','3','4','5','6','7','8','9','0'],
    ['Q','W','E','R','T','Y','U','I','O','P'],
    ['A','S','D','F','G','H','J','K','L','<'],
    ['^','Z','X','C','V','B','N','M',',','.'],
    ['SPACE', 'ENTER'],
]

KEY_W   = 65
KEY_H   = 50
KEY_GAP = 8
PANEL_H = 90

def dist(p1, p2):
    return math.hypot(p1[0]-p2[0], p1[1]-p2[1])

def draw_transparent_rect(frame, x, y, w, h, color, alpha, radius=10):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x+radius, y), (x+w-radius, y+h), color, -1)
    cv2.rectangle(overlay, (x, y+radius), (x+w, y+h-radius), color, -1)
    for cx, cy in [(x+radius,y+radius),(x+w-radius,y+radius),
                   (x+radius,y+h-radius),(x+w-radius,y+h-radius)]:
        cv2.circle(overlay, (cx,cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1-alpha, 0, frame)

def draw_text_center(frame, text, x, y, w, h,
                     font_scale=0.55, thickness=1, color=TEXT_COLOR,
                     font=cv2.FONT_HERSHEY_SIMPLEX):
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    tx = x + (w-tw)//2
    ty = y + (h+th)//2
    cv2.putText(frame, text, (tx, ty), font, font_scale, color, thickness, cv2.LINE_AA)

def build_keys(fw, fh):
    keys = []
    total_w = 10*KEY_W + 9*KEY_GAP
    start_x = (fw - total_w)//2
    rows_h  = len(ROWS)*KEY_H + (len(ROWS)-1)*KEY_GAP
    start_y = fh - rows_h - 20
    for row_i, row in enumerate(ROWS):
        ry = start_y + row_i*(KEY_H+KEY_GAP)
        if row_i == 4:
            sw = 7*KEY_W + 6*KEY_GAP
            ew = 3*KEY_W + 2*KEY_GAP
            keys.append(('SPACE', start_x, ry, sw, KEY_H))
            keys.append(('ENTER', start_x+sw+KEY_GAP, ry, ew, KEY_H))
        else:
            for col_i, label in enumerate(row):
                rx = start_x + col_i*(KEY_W+KEY_GAP)
                keys.append((label, rx, ry, KEY_W, KEY_H))
    return keys

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17),
]

def draw_hand(frame, landmarks, fw, fh):
    pts = [(int(lm.x*fw), int(lm.y*fh)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], (160,60,130), 1)
    for pt in pts:
        cv2.circle(frame, pt, 2, (200,100,180), -1)
    return pts

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, "hand_landmarker.task")

    if not os.path.exists(model_path):
        print("\n HATA: 'hand_landmarker.task' dosyasi bulunamadi!")
        print("   Indirme linki (tarayiciya yapistir):")
        print("   https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
        print("   Indirilen dosyayi main.py ile AYNI klasore koy.\n")
        sys.exit(1)

    base_opts = mp_tasks.BaseOptions(model_asset_path=model_path)
    opts = mp_vision.HandLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.4,
        min_hand_presence_confidence=0.4,
        min_tracking_confidence=0.3,
    )
    landmarker = mp_vision.HandLandmarker.create_from_options(opts)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    win_name = "Sanal Klavye"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    typed_text      = ""
    shift_on        = False
    last_click_time = 0
    CLICK_COOLDOWN  = 0.40
    keys            = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        if not keys:
            keys = build_keys(fw, fh)

        bg = np.zeros_like(frame)
        for i in range(fh):
            t = i/fh
            bg[i,:] = (int(10+t*30), int(t*5), int(30+t*60))
        frame = cv2.addWeighted(frame, 0.35, bg, 0.65, 0)

        draw_transparent_rect(frame, 20, 10, fw-40, PANEL_H, PANEL_BG, 0.85, 14)
        cv2.putText(frame, "Yazilan:", (40,44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200,150,220), 1, cv2.LINE_AA)
        disp = typed_text[-55:] if len(typed_text)>55 else typed_text
        cv2.putText(frame, disp+"|", (150,44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
        if shift_on:
            cv2.putText(frame, "SHIFT", (fw-120,44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, BLUE_BRIGHT, 2, cv2.LINE_AA)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        ts_ms     = int(time.time()*1000)
        result    = landmarker.detect_for_video(mp_image, ts_ms)

        index_tip  = None
        thumb_tip  = None
        pinch_dist = None

        if result.hand_landmarks:
            pts = draw_hand(frame, result.hand_landmarks[0], fw, fh)
            index_tip  = pts[8]
            thumb_tip  = pts[4]
            pinch_dist = dist(index_tip, thumb_tip)
            pc = (80,220,80) if pinch_dist<33 else (80,80,220)
            cv2.line(frame, index_tip, thumb_tip, pc, 2)
            cv2.circle(frame, index_tip, 8, (255,220,100), -1)
            cv2.circle(frame, thumb_tip, 6, (255,200, 80), -1)

        now = time.time()
        for (label, kx, ky, kw, kh) in keys:
            hovered = False
            if index_tip:
                ix, iy = index_tip
                if kx<=ix<=kx+kw and ky<=iy<=ky+kh:
                    hovered = True

            color = BLUE_MID  if hovered else BLUE_LIGHT
            alpha = 0.85      if hovered else KEY_ALPHA
            if label=='^' and shift_on:
                color = BLUE_BRIGHT; alpha = 0.90

            draw_transparent_rect(frame, kx, ky, kw, kh, color, alpha, 8)
            cv2.rectangle(frame, (kx,ky), (kx+kw,ky+kh),
                          (180,100,220) if hovered else BLUE_DARK, 1)

            disp_lbl = label
            if label not in ('SPACE','ENTER','<','^'):
                disp_lbl = label.upper() if shift_on else label.lower()
            elif label == '<':
                disp_lbl = 'BS'
            elif label == '^':
                disp_lbl = 'SHF'

            fs = 0.42 if label in ('SPACE','ENTER') else 0.52
            draw_text_center(frame, disp_lbl, kx, ky, kw, kh, fs)

            if (hovered and pinch_dist is not None
                    and pinch_dist<33
                    and now-last_click_time>CLICK_COOLDOWN):
                last_click_time = now
                draw_transparent_rect(frame, kx, ky, kw, kh, (255,255,255), 0.6, 8)
                if label=='<':
                    typed_text = typed_text[:-1]
                elif label=='^':
                    shift_on = not shift_on
                elif label=='SPACE':
                    typed_text += ' '
                elif label=='ENTER':
                    typed_text += '\n'
                else:
                    ch = label.upper() if shift_on else label.lower()
                    typed_text += ch
                    if shift_on:
                        shift_on = False

        if pinch_dist is not None:
            bx,by = 30, fh-30
            bw = 120
            filled = int(min(pinch_dist/80,1.0)*bw)
            cv2.rectangle(frame,(bx,by-10),(bx+bw,by+4),(60,30,80),-1)
            bc = (80,220,80) if pinch_dist<33 else (100,100,220)
            cv2.rectangle(frame,(bx,by-10),(bx+filled,by+4),bc,-1)
            cv2.putText(frame,f"Pinch: {int(pinch_dist)}px",
                        (bx,by-14),cv2.FONT_HERSHEY_SIMPLEX,0.38,(180,130,200),1,cv2.LINE_AA)

        cv2.putText(frame,"Hover:isaretparmagi | Click:Pinch | Q/ESC:Cikis",
                    (20,fh-10),cv2.FONT_HERSHEY_SIMPLEX,0.36,(150,100,180),1,cv2.LINE_AA)

        cv2.imshow(win_name, frame)
        k = cv2.waitKey(1)&0xFF
        if k==ord('q') or k==27:
            break

    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

if __name__=="__main__":
    main()
