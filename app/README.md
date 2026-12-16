# FishDet-M – Fish Detection App

PyQt5 desktop rebuild of the FishDet-M App demo.

## Run
    pip install -r requirements.txt
    python app.py                         # models = *.pt next to app.py
    python app.py --models-dir /path/to/weights   # or FISHDET_MODELS_DIR=...

## Features (as in the demo)
- Load Image / Load Folder / drag-and-drop onto the image area
- Model dropdown (every *.pt in the models folder, ordered v8 → v10 → 11 → 12, n/s/m/l/x)
- Confidence slider, Detect Single Image, Download Result
- Folder mode: Previous/Next, Run Folder Detection with per-image delay, Stop
- Status line ("Processing image 5 of 15: 13.jpg"), loading spinner, User Guide dialog

Models load lazily (ultralytics imported on first detection) and are cached per session.
Edit FOOTER_TEXT / CONTACT_TEXT at the top of app.py to change the footer and guide contact line.

## Look & feel
`assets/detection_icon.png` is the start-screen icon cropped from the demo video (also used as window icon).
The dropdown and delay spin box are styled via `BASE_QSS` with the chevrons in `assets/` on top of
Qt's Fusion style, so the app looks the same (Windows-11-like) on Windows and Linux instead of
following each OS's native widget style.
