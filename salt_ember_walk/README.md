# Salt & Ember walk sprites (Mara method, rendered with HyperFrames)

**Status: first pass, not approved.** Mike reviewed the first five characters and rejected the look; the automatic cuts need hand placement per view, as Mara had.

Turns an approved 8-view T-pose sheet into eight 24-frame walk sprite sheets, in the format Mara's approved walk uses:
`{E,SE,S,SW,W,NW,N,NE}.webp`, each 1920x1920 RGBA, 6x4 cells of 320x480, foot anchor `PX=160, PY=410`, `CYCLE=265`.

Nothing is repainted. Every visible pixel is cut from the approved sheet (`cut.py`), posed with Mara's bones, weights and
pinned-foot gait (`rig.py`, `gait.py`), and drawn by HyperFrames (`hf_index.html`, HTML to an RGBA PNG sequence).
The one difference from Mara's own build is the renderer: HyperFrames instead of Blender.

## Run

```
pip install opencv-python-headless numpy pillow
# put the approved sheet at sheets/<id>.png and Mara's steering page at src/MARA_STEER.html
python pipe/cut.py <id>            # layers + work/<id>/layers0.jpg, layers1.jpg (look at these)
python pipe/rig.py <id>            # poses for 8 directions x 24 frames
python pipe/render.py <id>         # HyperFrames render, sheets in out/<id>/, check.json, proof.jpg
python pipe/pack_html.py <id> "<Name>" him 20261223   # <ID>_WALK_STEER_ME_<date>.html
```

`chars/<id>.json` holds the per-character settings (all optional): `robe` (floor-length robe, no legs shown),
`boot_rows` (per view, where the boot leaves the cape), `side_sh` (where the T-pose hand sits in the two side views),
`pants_patch`, `pants_tol`, `scale`.

`reel/` is a HyperFrames composition that plays finished characters side by side for review.

The sheets and the outputs are not in this repository; they live in the MKM AI HUB on Drive.
