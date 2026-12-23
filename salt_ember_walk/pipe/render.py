"""Render the posed walk with HyperFrames (HTML -> RGBA png sequence), then pack Mara-format sprite sheets.
usage: python render.py <id> [--dirs S,E] [--skip-render]
out:  out/<id>/{E,SE,S,SW,W,NW,N,NE}.webp  (6x4 cells of 320x480, foot anchor 160,410)  + out/<id>/proof.jpg"""
import sys, os, json, base64, subprocess, argparse, shutil
import numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser(); ap.add_argument('cid'); ap.add_argument('--dirs', default='E,SE,S,SW,W,NW,N,NE'); ap.add_argument('--skip-render', action='store_true'); a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); WK = f'{ROOT}/work/{a.cid}'; OUT = f'{ROOT}/out/{a.cid}'; os.makedirs(OUT, exist_ok=True)
HF = ['node', os.path.expanduser('~/.claude/skills/hyperframes/scripts/plugin-cli.mjs')]
if not os.path.exists(HF[1]): HF = ['npx', '--yes', 'hyperframes@0.10.63']
DIRS = a.dirs.split(',')


def one(v):
    P = f'{WK}/hf/{v}'; shutil.rmtree(P, ignore_errors=True); os.makedirs(P + '/assets')
    d = json.load(open(f'{WK}/hf/assets/{v}.json')); d['tex'] = {}
    for L in d['layers']:
        d['tex'][L['tex']] = 'data:image/png;base64,' + base64.b64encode(open(f'{WK}/hf/assets/{L["tex"]}', 'rb').read()).decode()
    open(P + '/assets/data.js', 'w').write('window.WALK=' + json.dumps(d, separators=(',', ':')) + ';')
    shutil.copy(HERE + '/hf_index.html', P + '/index.html'); json.dump(dict(id=f'{a.cid}-{v}', name=f'{a.cid} walk {v}'), open(P + '/meta.json', 'w'))
    r = subprocess.run(HF + ['render', '--format', 'png-sequence', '-f', '24', '-o', 'frames', '--quiet', '-w', '1'], cwd=P, capture_output=True, text=True)
    n = len([f for f in os.listdir(P + '/frames')]) if os.path.isdir(P + '/frames') else 0
    if n != 24: raise SystemExit(f'{v}: HyperFrames wrote {n} frames\n{r.stdout[-1500:]}\n{r.stderr[-1500:]}')
    return v


if not a.skip_render:
    with ThreadPoolExecutor(3) as ex: print('rendered', list(ex.map(one, DIRS)))
proof = []
for v in DIRS:
    F = []
    for i in range(24):
        im = cv2.imread(f'{WK}/hf/{v}/frames/frame_{i + 1:06d}.png', -1).astype(np.float32)
        p = im.copy(); p[..., :3] *= p[..., 3:] / 255                       # shrink in premultiplied space so edges stay clean
        s = cv2.resize(p, (320, 480), interpolation=cv2.INTER_AREA); al = s[..., 3:]
        s[..., :3] = np.where(al > 0, s[..., :3] * 255 / np.maximum(al, 1e-3), 0)
        h = np.clip((410 - np.arange(480)) / 400, 0, 1)[:, None, None]; s[..., :3] *= np.array([.96, .96, .99]) * (.68 + .32 * h)   # Mara's sheet shading
        F.append(np.clip(s, 0, 255).astype(np.uint8))
    sheet = np.vstack([np.hstack(F[k * 6:k * 6 + 6]) for k in range(4)])
    cv2.imwrite(f'{OUT}/{v}.webp', sheet, [cv2.IMWRITE_WEBP_QUALITY, 88])
    row = []
    for i in (0, 3, 6, 9, 12, 15, 18, 21):
        f = F[i].astype(np.float32); t = np.full((480, 320, 3), (96, 104, 112), np.float32); t = t * (1 - f[..., 3:] / 255) + f[..., :3] * f[..., 3:] / 255
        cv2.line(t, (0, 410), (320, 410), (60, 60, 200), 1); row.append(t)
    r = np.ascontiguousarray(np.hstack(row).astype(np.uint8)); cv2.putText(r, v, (8, 30), 0, 1, (255, 255, 255), 2); proof.append(r)
P = np.vstack(proof).astype(np.uint8)
cv2.imwrite(f'{OUT}/proof.jpg', P, [1, 88])
for k in range(0, len(proof), 2): cv2.imwrite(f'{OUT}/proof_{k // 2}.jpg', np.vstack(proof[k:k + 2]).astype(np.uint8), [1, 85])
# checks: every cell has paint, alpha is real, feet sit on the anchor row
rep = {}
for v in DIRS:
    s = cv2.imread(f'{OUT}/{v}.webp', -1); assert s.shape == (1920, 1920, 4), s.shape
    lows = []
    for i in range(24):
        c = s[(i // 6) * 480:(i // 6 + 1) * 480, (i % 6) * 320:(i % 6 + 1) * 320, 3]; ys = np.where((c > 128).any(1))[0]; assert len(ys), (v, i); lows.append(int(ys.max()))
    rep[v] = dict(feet_row_min=min(lows), feet_row_max=max(lows), clear=float((s[..., 3] == 0).mean().round(3)), edge_touch=bool((s[..., 3].reshape(4, 480, 6, 320)[:, :, :, [0, -1]] > 40).any()))
json.dump(rep, open(f'{OUT}/check.json', 'w'), indent=1); print(json.dumps(rep))
