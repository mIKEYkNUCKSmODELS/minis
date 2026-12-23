"""Cut an approved 8-view T-pose sheet into flat painted layers (Mara method, generalised).
No repainting: every visible pixel is copied from the sheet. Landmarks are measured from the
silhouette, then per-character overrides from chars/<id>.json are applied.
usage: python cut.py <id>   (reads sheets/<id>.png, writes work/<id>/)"""
import numpy as np, cv2, json, os, sys

V = ['S', 'SE', 'E', 'NE', 'N', 'NW', 'W', 'SW']
C = 443; GY = 432; CX = 221.0; FIG = 412.0
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)


def runs(row):
    """[(x0,x1)] of consecutive True in a boolean row."""
    d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0] - 1))


def deep(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict): deep(a[k], v)
        else: a[k] = v
    return a


def normalise(sheet, cfg):
    """Split the sheet into 8 cells; put every view at the same scale, feet on row GY, body on column CX."""
    cells = {}
    for i, v in enumerate(V):
        x, y = round(i % 4 * (sheet.shape[1] / 4)), i // 4 * (sheet.shape[0] // 2)
        cells[v] = sheet[y:y + sheet.shape[0] // 2, x:x + int(sheet.shape[1] / 4)].astype(np.float32)
    H = np.median([np.ptp(np.where((c[..., 3] > 128).any(1))[0]) for c in cells.values()])
    s = cfg.get('scale') or (1.0 if 395 <= H <= 432 else FIG / H)
    out = {}
    for v, c in cells.items():
        A = c[..., 3] > 128; ys = np.where(A.any(1))[0]; top, bot = ys.min(), ys.max(); h = bot - top
        head = A[top:top + int(h * .13)].sum(0); hx = (head * np.arange(len(head))).sum() / head.sum()
        r = A[bot - int(h * .075):bot - int(h * .03)].any(0); xs = np.where(r)[0]; fx = (xs.min() + xs.max()) / 2
        cx = cfg.get('centre', {}).get(v, (hx + fx) / 2)
        M = np.float32([[s, 0, CX - s * cx], [0, s, GY - s * bot]])
        if s == 1: M[:, 2] = np.round(M[:, 2])          # whole-pixel move: the art is copied exactly
        p = c.copy(); p[..., :3] *= p[..., 3:] / 255
        w = cv2.warpAffine(p, M, (C, C), flags=cv2.INTER_CUBIC if s != 1 else cv2.INTER_NEAREST)
        a = np.clip(w[..., 3:], 0, 255); w[..., :3] = np.where(a > 0, w[..., :3] * 255 / np.maximum(a, 1e-3), 0); w[..., 3:] = a
        out[v] = np.clip(w, 0, 255)
    return out, float(s)


def measure(im, cfg):
    """Rows and columns of the joints, per view, from the silhouette."""
    m = {}
    tops, ays = [], []
    for v in V:
        A = im[v][..., 3] > 128; ys, xs = np.where(A); tops.append(ys.min())
        if v not in 'EW':
            for sl in (slice(xs.min(), xs.min() + 14), slice(xs.max() - 13, xs.max() + 1)):
                ays.append(np.where(A[:, sl].any(1))[0].mean())
    ay = cfg.get('ay') or float(np.median(ays)); top = float(np.median(tops))
    boot = cfg.get('boot_row', 346)
    boot0 = boot
    for v in V:
        A = im[v][..., 3] > 128; g = {}; boot = cfg.get('boot_rows', {}).get(v, boot0); g['boot'] = boot
        # ---- legs: runs of paint between the boot tops and the ankles
        if not cfg.get('robe'):
            # track each boot upward from the ankle, so cloak tails hanging beside a leg are never taken for leg
            R0 = [r for r in runs(A[418:425].all(0)) if r[1] - r[0] > 5]
            if not R0: R0 = [r for r in runs(A[420]) if r[1] - r[0] > 5]
            R0 = sorted(sorted(R0, key=lambda r: r[0] - r[1])[:2])
            if v not in cfg.get('boot_rows', {}):  # a cape that hangs past the boot tops: the leg starts where the boot leather shows
                x0_, x1_ = int(R0[0][0]) - 2, int(R0[-1][1]) + 3; ref = im[v][410:424, x0_:x1_]; bl = lab(ref[..., :3][ref[..., 3] > 200]); bm = np.median(bl, 0)
                row = 424; miss = 0
                for y in range(409, boot0 - 1, -1):
                    px = im[v][y, x0_:x1_]; ok = px[:, 3] > 200
                    if ok.sum() < 4: continue
                    d = lab(px[ok][:, :3]) - bm; like = ((np.abs(d[:, 0]) < 26) & (np.hypot(d[:, 1], d[:, 2]) < 11)).mean()
                    miss = miss + 1 if like < .4 else 0
                    if miss >= 5: row = y + 5; break
                else: row = boot0
                boot = int(row) if row > boot0 + 8 else boot0; g['boot'] = boot
            gaps = []  # where the paint between the two boots opens, lowest rows first
            for y in range(425, boot - 1, -1):
                rr = [r for r in runs(A[y]) if r[1] - r[0] > 5 and r[1] >= R0[0][0] - 4 and r[0] <= R0[-1][1] + 4]
                if len(rr) >= 2:
                    k = int(np.argmax([rr[i + 1][0] - rr[i][1] for i in range(len(rr) - 1)])); gaps.append((rr[k][1] + rr[k + 1][0]) / 2)
            two = (len(R0) == 2 or len(gaps) > 12) and v not in 'EW'; two = cfg.get('two_legs', {}).get(v, two)
            if two and len(R0) == 1: mid = int(np.median(gaps[:12])) if gaps else (R0[0][0] + R0[0][1]) // 2; R0 = [(R0[0][0], mid), (mid + 1, R0[0][1])]
            if not two: R0 = [(R0[0][0], R0[-1][1])]
            cur = [list(map(float, r)) for r in R0]; Y = []; tr = [[] for _ in cur]; wmax = [max(30, (c[1] - c[0]) * cfg.get('calf', 1.45)) for c in cur]
            for y in range(425, boot - 1, -1):
                rr = runs(A[y])
                for i, c in enumerate(cur):
                    hit = [r for r in rr if r[1] >= c[0] - 3 and r[0] <= c[1] + 3]
                    if hit:
                        l = max(min(r[0] for r in hit), c[0] - 1); r_ = min(max(r[1] for r in hit), c[1] + 1)
                        if r_ - l > wmax[i]: l, r_ = max(l, c[0]), min(r_, c[1])
                        if l < r_: c[0], c[1] = l, r_
                if len(cur) == 2 and cur[0][1] >= cur[1][0]: mid = (cur[0][1] + cur[1][0]) / 2; cur[0][1] = mid; cur[1][0] = mid
                Y.append(y)
                for i, c in enumerate(cur): tr[i].append(tuple(c))
            for y in range(426, 434):  # the soles: same columns as the ankle, opened to the paint
                rr = runs(A[y]) if y < C else []
                Y.insert(0, y)
                for i in range(len(cur)):
                    c0 = tr[i][0]; hit = [r for r in rr if r[1] >= c0[0] - 6 and r[0] <= c0[1] + 6]
                    tr[i].insert(0, (min([c0[0]] + [r[0] for r in hit]), max([c0[1]] + [r[1] for r in hit])) if not two else c0)
            Y = np.array(Y[::-1]); legs = {}
            for i, k in enumerate('AB'[:len(cur)]):
                legs[k] = (np.array([t[0] for t in tr[i]][::-1], float), np.array([t[1] for t in tr[i]][::-1], float))
            if two:  # feet may spread wider than the shin at the sole: open the outer sides only
                for y_i, y in enumerate(Y):
                    if y > 425:
                        rr = runs(A[y]) if y < C else []
                        if rr: legs['A'][0][y_i] = min(legs['A'][0][y_i], min(r[0] for r in rr if r[1] >= legs['A'][0][y_i] - 8) if any(r[1] >= legs['A'][0][y_i] - 8 for r in rr) else legs['A'][0][y_i]); legs['B'][1][y_i] = max(legs['B'][1][y_i], max(r[1] for r in rr if r[0] <= legs['B'][1][y_i] + 8) if any(r[0] <= legs['B'][1][y_i] + 8 for r in rr) else legs['B'][1][y_i])
            for k, (l, r) in legs.items():
                shin = (Y > 388) & (Y < 408); knee = Y < boot + 12
                an = float(np.median((l + r)[shin] / 2)); kn = float(np.median((l + r)[knee] / 2))
                if v in 'EW':  # the boot run includes the toe: the shin sits over the heel end
                    w0 = float(np.median((r - l)[knee])); an = float(np.median(l[shin]) + w0 / 2) if v == 'E' else float(np.median(r[shin]) - w0 / 2)
                g['leg' + k] = dict(Y=Y.tolist(), l=(l - 2).tolist(), r=(r + 2).tolist(), j=[kn, kn, an])
        # ---- arms (not in the two side views: those borrow the front view's arms)
        if v not in 'EW':
            band = A[int(ay - 45):int(ay + 60)]; th = band.sum(0).astype(float); xs = np.where(th > 0)[0]; arms = []
            for s, tip in ((-1, xs.min()), (1, xs.max())):
                n = int(abs(CX - tip)); prof = np.array([th[int(tip - s * i)] for i in range(n)])
                t0 = np.median(prof[int(n * .12):int(n * .45)])
                big = np.where(prof[int(n * .3):] > 1.75 * t0 + 6)[0]
                cut = tip - s * (int(n * .3) + (big[0] if len(big) else n * .5) - 3)
                cut = tip - s * min(abs(cut - tip), n - 34)
                arms.append(dict(side=s, tip=int(tip), cut=float(cut)))
            g['arms'] = arms
        m[v] = g
    return dict(ay=ay, top=top, boot=boot0, views=m)


def lab(p): return cv2.cvtColor((p / 255).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)


def main(cid):
    cfgp = f'{ROOT}/chars/{cid}.json'; cfg = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
    W = f'{ROOT}/work/{cid}'; os.makedirs(W, exist_ok=True)
    sheet = cv2.imread(f'{ROOT}/sheets/{cid}.png', -1)
    im, scale = normalise(sheet, cfg)
    M = measure(im, cfg); deep(M, cfg.get('measure', {}))
    ay, boot = M['ay'], M['boot']; dy = ay - 94
    for v in V:  # bleed colour under transparent pixels so edges never fringe
        a = (im[v][..., 3] > 200).astype(np.uint8)
        d, lb = cv2.distanceTransformWithLabels(1 - a, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        ys, xs = np.where(a > 0); lut = np.zeros((lb.max() + 1, 3), np.float32); lut[lb[ys, xs]] = im[v][ys, xs, :3]
        im[v][..., :3] = np.where(a[..., None] > 0, im[v][..., :3], lut[lb]); im[v][..., 3][im[v][..., 3] < 24] = 0
        cv2.imwrite(f'{W}/v_{v}.png', im[v].astype(np.uint8))
    yy, xx = np.mgrid[0:C, 0:C].astype(np.float32)
    robe = bool(cfg.get('robe')); mu = None
    if not robe:  # what colour are the trousers? sampled from the painted leg, front view
        pp = cfg.get('pants_patch'); g = M['views']['S']['legA']
        if not pp: pp = [boot - 75, boot - 8, g['j'][1] - 12, g['j'][1] + 12]
        pv = cfg.get('pants_view', 'S'); ref = im[pv][int(pp[0]):int(pp[1]), int(pp[2]):int(pp[3])]
        R = lab(ref[..., :3][ref[..., 3] > 200]); R = R[R[:, 0] > 18]; mu = R.mean(0); sd = R.std(0)
        pbgr = ref[..., :3][ref[..., 3] > 200].mean(0); print('pants lab', mu.round(1), sd.round(1), 'patch', pp)
    tol = cfg.get('pants_tol', [16, 7, 6])
    out = {'_': dict(ay=ay, top=M['top'], boot=boot, scale=scale, robe=robe, dy=dy)}
    for v in V:
        m = im[v]; al = m[..., 3]; base = np.ones((C, C), np.float32); P = {}; g = M['views'][v]; out[v] = {}; boot = g.get('boot', M['boot'])
        for i, arm in enumerate(g.get('arms', [])):
            s = arm['side']; cut = arm['cut']; x0, x1 = cut + s * 6, cut - s * 6
            line = x0 + (yy - (75 + dy)) * (x1 - x0) / 41
            jag = 3 * np.sin(yy * .9) + 2 * np.sin(yy * .37 + 1)
            l2 = np.where(yy > 116 + dy, x1 + s * (1 + jag * (yy > 124 + dy)), line)
            lo_ = cfg.get('arm_lo', 28)
            mask = ((xx - l2) * s > 0) & (yy > ay - cfg.get('arm_hi', 26)) & (yy < ay + max(72, lo_))
            layer = m.copy(); soft = np.clip((xx - line) * s + 6, 0, 1)
            layer[..., 3] = al * soft * ((yy > ay - cfg.get('arm_hi', 26)) & (yy < ay + lo_)); base[mask] = 0
            P[f'arm{i}'] = layer
            piv = arm.get('piv', cut - s * 10); span = abs(arm['tip'] - piv)
            out[v][f'arm{i}'] = dict(side=s, piv=float(piv), elbow=float(arm.get('elbow', piv + s * span * .42)), tip=int(arm['tip']),
                                     hang=float(arm.get('hang', piv)))
        isp = np.zeros((C, C), np.float32); legs = [k for k in g if k[:3] == 'leg']
        X = {}
        if legs:
            L3 = lab(m[..., :3]).reshape(C, C, 3)
            pant = np.exp(-(((L3[..., 1] - mu[1]) / tol[1]) ** 2 + ((L3[..., 2] - mu[2]) / tol[2]) ** 2 + ((L3[..., 0] - mu[0]) / tol[0]) ** 2) / 2)
            dark = L3[..., 0] < 16
            score = cv2.GaussianBlur(np.where(dark, .0, pant), (0, 0), 2.2) / (cv2.GaussianBlur(np.where(dark, 0, 1.), (0, 0), 2.2) + .05)
            isp = (score > cfg.get('pants_thr', .42)).astype(np.uint8)
            isp = cv2.morphologyEx(isp, cv2.MORPH_CLOSE, np.ones((7, 7))); isp = cv2.morphologyEx(isp, cv2.MORPH_OPEN, np.ones((5, 5)))
            isp[:cfg.get('pants_top', 250)] = 0
            inleg = np.zeros((C, C), bool)
            for k in legs:
                q = g[k]; Y = np.array(q['Y']); l = np.interp(yy[:, 0], Y, q['l']); r = np.interp(yy[:, 0], Y, q['r'])
                # above the boots the leg may be wider than the boot: open the outer side, keep the line between the legs
                wide = np.clip((boot - yy[:, 0]) / 30, 0, 1) * cfg.get('thigh_extra', 14)
                if len(legs) == 2:
                    if k == 'legA': l = l - wide
                    else: r = r + wide
                else: l, r = l - wide, r + wide
                for (yo, lo2, ro2) in cfg.get('leg_x', {}).get(v, {}).get(k, []):  # hand overrides: [row, left, right]
                    pass
                X[k] = (l[:, None], r[:, None]); inleg |= (xx >= l[:, None] - 1) & (xx <= r[:, None] + 1)
            isp[boot:][inleg[boot:]] = 1; isp[~inleg] = 0
            n, lb, st, _ = cv2.connectedComponentsWithStats(isp)  # keep only what touches the boots
            keep = set(np.unique(lb[boot])) - {0}; isp = np.isin(lb, list(keep)).astype(np.float32)
        ismk = cv2.GaussianBlur(isp, (0, 0), .7)
        for k in legs:
            q = g[k]; xl, xr = X[k]
            col = (isp > 0) & (xx >= xl) & (xx <= xr); cnt = col.sum(1); wd = (xr - xl).ravel()
            y0 = boot
            while y0 > 228 and cnt[y0 - 1] > .3 * wd[y0 - 1]: y0 -= 1
            y0 = int(cfg.get('y0', {}).get(v, {}).get(k, y0)); q['y0'] = y0
            lay = m.copy(); lay[..., 3] = al * np.clip(xx - xl + .5, 0, 1) * np.clip(xr - xx + .5, 0, 1); lay[:y0, :, 3] = 0
            gm = np.clip(cv2.GaussianBlur(cv2.dilate(isp, np.ones((3, 3))), (0, 0), .8) * 1.3, 0, 1); lay[y0:boot, :, 3] *= gm[y0:boot]
            core = cv2.morphologyEx((lay[..., 3] > 128).astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
            n3, lb3, st3, _ = cv2.connectedComponentsWithStats(core)   # thin slivers and loose scraps beside the leg stay with the cloak
            if n3 > 1: core = (lb3 == 1 + np.argmax(st3[1:, 4])).astype(np.uint8)
            core = cv2.GaussianBlur(cv2.dilate(core, np.ones((9, 9))).astype(np.float32), (0, 0), .8); lay[y0:, :, 3] *= core[y0:]   # also drops the other boot's outline
            # continue the leg up under the cloak (never seen at rest; shows only if a stride opens the hem)
            cx = q['j'][1]; hw = 17 if v in 'EW' else 15.5
            r0 = slice(max(0, y0 - 124), y0); w = hw + (y0 - yy[r0]) * .03
            band = np.clip(w - np.abs(xx[r0] - cx) + .5, 0, 1) * 255
            colr = pbgr.astype(np.float32) * .8; stripe = (np.sin((xx[r0] * .35 + yy[r0] * .16)) > .55)[..., None]
            if cfg.get('under', 'art') == 'art':  # the same painted column, kept under the cloak: what a stride uncovers is his own art
                src_ = m[r0]; have = (src_[..., 3:] > 128); w2 = w + 6
                lay[r0, :, :3] = np.where(have, src_[..., :3] * cfg.get('under_dim', .8), colr)
                lay[r0, :, 3] = np.clip(w2 - np.abs(xx[r0] - cx) + .5, 0, 1) * 255 * have[..., 0]
            else: lay[r0, :, :3] = np.where(stripe, colr * .35, colr); lay[r0, :, 3] = band
            sh_ = [.38, .55, 1] if cfg.get('under', 'art') != 'art' else [.8, .9, 1]
            shade = np.interp(yy[:, 0], [y0 - 60, y0 - 10, y0 + 45], sh_)[:, None, None]; lay[..., :3] *= shade
            lay[:226, :, 3] = 0
            P[k] = lay; out[v][k] = dict(j=q['j'], y0=y0)
        if legs:  # a dark lining behind the leg openings of the cloak, so a stride never opens a see-through hole
            bk = np.zeros((C, C, 4), np.float32); hole = cv2.dilate(isp, np.ones((9, 9))); hole[boot - 4:] = 0
            cloth = cv2.GaussianBlur(((al > 128) & (isp == 0)).astype(np.float32), (0, 0), 9)   # only where cloak surrounds the opening
            bk[..., :3] = pbgr.astype(np.float32) * .28; bk[..., 3] = 255 * np.clip(cv2.GaussianBlur(hole, (0, 0), 1.2) * 1.4, 0, 1) * (al > 128) * np.clip((cloth - .42) * 8, 0, 1)
            P['back'] = bk
        body = m.copy(); body[..., 3] = al * base * (1 - ismk)
        sp = cfg.get('split', 159 + dy)
        up = body.copy(); up[..., 3] *= np.clip(sp + 9 - yy, 0, 1); lo = body.copy(); lo[..., 3] *= np.clip(yy - (sp - 9), 0, 1)
        P['upper'] = up; P['skirt'] = lo
        for k in ('upper', 'skirt'):
            n2, lb2, st2, _ = cv2.connectedComponentsWithStats((P[k][..., 3] > 40).astype(np.uint8))
            if n2 > 1:
                big = 1 + np.argmax(st2[1:, 4]); P[k][..., 3] *= cv2.dilate((lb2 == big).astype(np.uint8), np.ones((3, 3)))
        if legs:  # boot edges the leg columns missed must travel with the boot, not hang from the cloak as a loop
            sk = (P['skirt'][..., 3] > 40).astype(np.uint8)
            solid = cv2.dilate(cv2.morphologyEx(sk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))), np.ones((5, 5)))
            near = cv2.dilate(inleg.astype(np.uint8), np.ones((1, 31)))
            thin = ((sk > 0) & (solid == 0) & (yy >= boot - 2) & (near > 0)).astype(np.float32)
            if len(legs) == 2: mid = (X['legA'][1] + X['legB'][0]) / 2; sel = {'legA': xx <= mid, 'legB': xx > mid}
            else: sel = {legs[0]: np.ones((C, C), bool)}
            for k in legs: P[k][..., 3] = np.maximum(P[k][..., 3], al * thin * sel[k])
            P['skirt'][..., 3] *= 1 - thin
        for k, l in P.items(): cv2.imwrite(f'{W}/L_{v}_{k}.png', np.clip(l, 0, 255).astype(np.uint8))
    json.dump(out, open(f'{W}/parts.json', 'w'), indent=1)
    # ---- proof sheets: landmarks drawn on the art, and every layer on its own
    rows = []
    for v in V:
        t = np.full((C, C, 3), (200, 190, 120), np.float32); l = im[v]; t = t * (1 - l[..., 3:] / 255) + l[..., :3] * l[..., 3:] / 255
        t = np.ascontiguousarray(t.astype(np.uint8)); o = out[v]; g = M['views'][v]
        cv2.line(t, (0, int(ay)), (C, int(ay)), (255, 255, 0), 1); cv2.line(t, (int(CX), 0), (int(CX), C), (255, 255, 0), 1); cv2.line(t, (0, g.get('boot', boot)), (C, g.get('boot', boot)), (0, 255, 255), 1)
        for k in g:
            if k[:3] == 'leg':
                q = g[k]; Y = q['Y']
                for a_, b_ in zip(zip(q['l'], Y), zip(q['r'], Y)): t[int(a_[1]), int(a_[0])] = (0, 255, 0); t[int(b_[1]), min(C - 1, int(b_[0]))] = (0, 255, 0)
                cv2.line(t, (int(q['j'][1]) - 20, q['y0']), (int(q['j'][1]) + 20, q['y0']), (0, 0, 255), 2)
                cv2.circle(t, (int(q['j'][2]), 412), 4, (255, 0, 255), -1); cv2.circle(t, (int(q['j'][1]), 335), 4, (255, 0, 255), -1)
        for i in range(2):
            if f'arm{i}' in o:
                q = o[f'arm{i}']; c_ = g['arms'][i]['cut']; cv2.line(t, (int(c_), int(ay - 30)), (int(c_), int(ay + 30)), (0, 0, 255), 2)
                cv2.circle(t, (int(q['elbow']), int(ay)), 4, (255, 0, 0), -1); cv2.circle(t, (int(q['piv']), int(ay)), 4, (0, 128, 255), -1)
        cv2.putText(t, v, (6, 24), 0, .8, (0, 0, 0), 2); r = [t.astype(np.float32)]
        for k in ['upper', 'skirt', 'legA', 'legB', 'arm0', 'arm1']:
            f = f'{W}/L_{v}_{k}.png'; t2 = np.full((C, C, 3), (200, 190, 120), np.float32)
            if os.path.exists(f) and k in list(P) + ['legA', 'legB', 'arm0', 'arm1'] and (k in out[v] or k in ('upper', 'skirt')):
                l = cv2.imread(f, -1).astype(np.float32); t2 = t2 * (1 - l[..., 3:] / 255) + l[..., :3] * l[..., 3:] / 255
            r.append(t2)
        rows.append(np.hstack([cv2.resize(x, (300, 300), interpolation=cv2.INTER_AREA) for x in r]))
    cv2.imwrite(f'{W}/layers0.jpg', np.vstack(rows[:4]), [1, 88]); cv2.imwrite(f'{W}/layers1.jpg', np.vstack(rows[4:]), [1, 88])
    print(cid, 'scale', round(scale, 3), 'arm row', round(ay, 1), 'boot row', boot, {v: {k: out[v][k].get('y0') for k in out[v] if k[:3] == 'leg'} for v in V})


if __name__ == '__main__': main(sys.argv[1])
