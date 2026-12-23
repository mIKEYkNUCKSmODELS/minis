"""8-direction walk poses (Mara method). Same bones, weights and gait as Mara's 3_walk.py, with the Blender
armature replaced by the same linear-blend skinning done here; HyperFrames draws the posed meshes.
usage: python rig.py <id> [--tilt 30]  -> work/<id>/hf/assets/<DIR>.json + layer textures"""
import sys, json, math, os, argparse
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gait as G

ap = argparse.ArgumentParser(); ap.add_argument('cid'); ap.add_argument('--tilt', type=float, default=30)
ap.add_argument('--dirs', default='S,SE,E,NE,N,NW,W,SW'); ap.add_argument('--n', type=int, default=24); a = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); HERE = f'{ROOT}/work/{a.cid}'
PARTS = json.load(open(HERE + '/parts.json')); CFG = PARTS['_']
cfgp = f'{ROOT}/chars/{a.cid}.json'; USER = json.load(open(cfgp)) if os.path.exists(cfgp) else {}
OUT = HERE + '/hf/assets'; os.makedirs(OUT, exist_ok=True)
N = a.n; p = math.radians(a.tilt); KV, KD = math.cos(p), math.sin(p)
W, H = 320, 480; GY = 430.; CX = 221.; C = 443
DY = CFG['dy']; ROBE = CFG['robe']; TOP = CFG['top']
HEAD = dict(E=0, SE=45, S=90, SW=135, W=180, NW=225, N=270, NE=315)
T1, T2 = 102., 78.
SK = USER.get('skirt_swing', .62 if not ROBE else .3)      # how far the cloak follows the thigh
ARM_SW = USER.get('arm_swing', 1.)


def ik(hf, hu, af, au):
    d = np.array([af - hf, au - hu]); D = min(np.linalg.norm(d), T1 + T2 - .5)
    b = math.acos(np.clip((T1 * T1 + D * D - T2 * T2) / (2 * T1 * D), -1, 1))
    th = math.atan2(d[0], -d[1]) + b; return hf + T1 * math.sin(th), hu - T1 * math.cos(th)


def basis(h):
    t = math.radians(h); f = np.array([math.cos(t), math.sin(t)]); return f, np.array([-f[1], f[0]])


def scr(v): return np.array([v[0], -v[1] * KD + v[2] * KV])  # (x, toward camera, up) -> screen (x, up)


def P2(x, y): return np.array([x - CX, GY - y])  # art pixel -> (right, up) from the ground point


S = lambda x, a0, b0: (lambda t: t * t * (3 - 2 * t))(min(1, max(0, (x - a0) / (b0 - a0))))


def build(v):
    f, r = basis(HEAD[v]); pt = PARTS[v]; side_view = v in 'EW'
    left_is_R = r[0] < 0
    has_legs = 'legA' in pt
    legs = {}
    for s in 'RL':
        k = 'legA'
        if 'legB' in pt: k = 'legA' if (s == 'R') == left_is_R else 'legB'
        legs[s] = k
    arms = {}
    for s in 'RL':
        if side_view: src = 'S'; i = 0 if s == 'R' else 1
        else: src = v; i = 0 if (s == 'R') == left_is_R else 1
        arms[s] = (src, i, PARTS[src][f'arm{i}'])
    if has_legs: J = {s: pt[legs[s]]['j'] for s in 'RL'}
    else:
        hw0 = 0 if side_view else 22 * abs(r[0]); J = {s: [CX + (-1 if (s == 'R') == left_is_R else 1) * hw0] * 3 for s in 'RL'}
    rest = {}
    rest['body'] = ((CX, GY), (CX, GY - 200)); rest['chest'] = ((CX, 232), (CX, 92 + DY)); rest['head'] = ((CX, 78 + DY), (CX, 20 + DY)); rest['hair'] = ((CX, 40 + DY), (CX, 100 + DY))
    for s in 'RL':
        j = J[s]; rest['thigh' + s] = ((j[0], 233), (j[1], 335)); rest['shin' + s] = ((j[1], 335), (j[2], 412))
        toe = {'S': (0, 16), 'N': (0, -9), 'E': (34, 8), 'W': (-34, 8), 'SE': (24, 10), 'SW': (-24, 10), 'NE': (24, 6), 'NW': (-28, 6)}[v]; rest['foot' + s] = ((j[2], 412), (j[2] + toe[0], 412 + toe[1]))
        q = arms[s][2]; rest['arm' + s] = ((q['piv'], 94 + DY), (q['elbow'], 95 + DY)); rest['fore' + s] = ((q['elbow'], 95 + DY), (q['tip'], 98 + DY))
        if not side_view: q2 = q['piv']; rest['flap' + s] = ((q2, 80 + DY), (q2 + q['side'] * 30, 80 + DY))
        rest['skirt' + s] = ((j[0], 190), (j[0], 300))
    R = {n: (P2(*h), P2(*t)) for n, (h, t) in rest.items()}
    layers = []

    def layer(name, img, z, wfun, dim=1.):
        im = cv2.imread(img, -1); al = im[..., 3]
        ys, xs = np.where(al > 5)
        if not len(ys): return None
        x0, x1, y0, y1 = xs.min() - 2, xs.max() + 2, ys.min() - 2, ys.max() + 2
        gx = np.linspace(x0, x1, max(3, int((x1 - x0) / 5))); gy = np.linspace(y0, y1, max(3, int((y1 - y0) / 5)))
        vs = [(x, y) for y in gy for x in gx]; nx = len(gx)
        tris = []
        for i in range(len(gy) - 1):
            for j in range(nx - 1):
                q0, q1, q2, q3 = i * nx + j, i * nx + j + 1, (i + 1) * nx + j + 1, (i + 1) * nx + j; tris += [q0, q1, q2, q0, q2, q3]
        bones = sorted({b for x, y in vs for b, q in wfun(x, y).items() if q > 1e-3})
        Wm = np.zeros((len(vs), len(bones)), np.float32); loc = np.zeros((len(vs), len(bones), 2), np.float32)
        for i, (x, y) in enumerate(vs):
            w = {b: q for b, q in wfun(x, y).items() if q > 1e-3}; tot = sum(w.values()); pq = P2(x, y)
            for b, q in w.items():
                h, t = R[b]; d = (t - h) / np.linalg.norm(t - h); k = bones.index(b); Wm[i, k] = q / tot
                loc[i, k] = (np.dot(pq - h, (d[1], -d[0])), np.dot(pq - h, d))
        tex = f'{a.cid}_{os.path.basename(img)}'
        big = cv2.resize(im, (C * 2, C * 2), interpolation=cv2.INTER_CUBIC); cv2.imwrite(f'{OUT}/{tex}', big)
        L = dict(name=name, tex=tex, dim=dim, z=[z] * N, uv=[c for x, y in vs for c in ((x + .5) / C, (y + .5) / C)], tris=tris, pos=[], _b=bones, _W=Wm, _l=loc)
        layers.append(L); return L

    def wleg(s):
        def w(x, y):
            k = S(y, 318, 352); an = S(y, 398, 418); return {'thigh' + s: 1 - k, 'shin' + s: k * (1 - an), 'foot' + s: k * an}
        return w

    def warm(s):
        e = arms[s][2]['elbow']; sd = arms[s][2]['side']
        def w(x, y): k = S((x - e) * sd, -9, 9); return {'arm' + s: 1 - k, 'fore' + s: k}
        return w

    def wup(x, y):
        h = 1 - S(y, 62 + DY, 86 + DY); w = {'chest': 1 - h, 'head': h}
        if h > 0 and y > 30 + DY:  # hair drags behind the skull
            q = S(abs(x - CX), 18, 40) * S(y, 25 + DY, 75 + DY) * .8; w['hair'] = q * h; w['head'] = h * (1 - q)
        if not side_view:
            for s in 'RL':
                q = arms[s][2]; o = S((x - q['piv']) * q['side'], -16, 8) * (1 - S(y, 128 + DY, 152 + DY)) * (1 - h)
                if o > 0: w['flap' + s] = w.get('flap' + s, 0) + o; w['chest'] -= o
        w['chest'] = max(0, w['chest']); return w

    jx = {s: J[s][0] for s in 'RL'}

    def wsk(x, y):
        k = S(y, 186, 300)
        if side_view or jx['R'] == jx['L']: lo = {'skirtR': .5, 'skirtL': .5}
        else:
            c = (jx['R'] + jx['L']) / 2; t = S(x, c - 22, c + 22); R_ = 1 - t if jx['R'] < jx['L'] else t; lo = {'skirtR': R_, 'skirtL': 1 - R_}
        return {'chest': 1 - k, 'skirtR': k * lo['skirtR'], 'skirtL': k * lo['skirtL']}

    near = 'R' if r[1] > .1 else 'L' if r[1] < -.1 else None
    I = lambda k, vv=v: f'{HERE}/L_{vv}_{k}.png'
    LO = {}
    for s in 'RL':
        far = near and s != near
        if has_legs: LO[s] = layer('leg' + s, I(legs[s]), .10 if far else .20, wleg(s), .62 if far else 1.)
        src, i, _ = arms[s]
        z = .05 if far else (.60 if side_view else .40)
        layer('arm' + s, I(f'arm{i}', src), z, warm(s), .6 if far else 1.)
    if has_legs and os.path.exists(I('back')): layer('back', I('back'), .07, wsk)
    layer('skirt', I('skirt'), .30, wsk); layer('upper', I('upper'), .50, wup)

    def xf(n, h, t, wid=1.):
        h = np.array(h, float); t = np.array(t, float); d = t - h; Ln = np.linalg.norm(d); rh, rt = R[n]; rl = np.linalg.norm(rt - rh)
        d = d / max(Ln, 1e-6); return (h, np.array([d[1], -d[0]]) * wid, d * (Ln / rl))

    up = lambda y: (GY - y)
    for fr in range(N):
        ph = fr / N; bob = G.hiph(ph) - 197; sway = 5 * math.cos(2 * math.pi * (ph - .31)); tw = 2 * math.pi * ph
        off = scr((r[0] * -sway * -1, r[1] * sway, 0)); body = lambda x, y, ex=0: np.array([(x - CX) + off[0] * 1. + ex, up(y) * KV + bob * KV + off[1]])
        lean = 5.5 * (f[0]); roll = 1.6 * math.sin(tw) * (1 if abs(r[0]) > .3 else 0) * (-1 if left_is_R else 1)

        def rot(q, o, deg):
            t = math.radians(deg); m = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); return o + m @ (q - o)
        o = body(CX, 232); ch = lambda q: rot(q, o, -lean + roll)
        pose = {}
        pose['body'] = xf('body', body(CX, GY), body(CX, GY - 200))
        pose['chest'] = xf('chest', o, ch(body(CX, 92 + DY)))
        nk = ch(body(CX, 78 + DY)); hd = nk + np.array([0, 58 * (KV + .10)]); pose['head'] = xf('head', nk, rot(hd, nk, -lean * .4 - roll * .8 + 1.2 * math.sin(2 * tw)))
        hh = rot(body(CX, 40 + DY) + np.array([0, 38 * .10]), nk, 0); pose['hair'] = xf('hair', ch(hh), ch(hh) + np.array([-f[0] * 2.5 + 2.2 * math.sin(tw - 1.1), -60 * (KV + .1) + 2.5 * math.sin(2 * tw - 1.4)]))
        for s in 'RL':
            sg = 1 if s == 'R' else -1; q = (ph + (0 if s == 'R' else .5)) % 1
            af, au, pit, pr_ = G.leg(q)
            if not near and has_legs: LO[s]['z'][fr] = .2 + .05 * (af * f[1] + (4 if s == 'R' else 0)) / 90
            hw = abs(jx['R'] - jx['L']) / 2 / max(.35, abs(r[0])) if not side_view else 22; hw = min(hw, 24)
            hu = G.hiph(ph); kf, ku = ik(pr_, hu, af, au)
            lat = hw * .6  # ankles track nearer the midline than the hips
            hipS = body(jx[s], 233)
            base = scr((r[0] * sg * hw, r[1] * sg * hw, hu))
            Pj = lambda fw, uu, la: scr((f[0] * fw + r[0] * sg * la, f[1] * fw + r[1] * sg * la, uu))
            shift = np.array([hipS[0] - base[0], 0]) if not side_view else np.array([jx[s] - CX, 0])
            hp = Pj(pr_, hu, hw) + shift; kn = Pj(kf, ku, (hw + lat) / 2) + shift; an = Pj(af, au, lat) + shift
            pose['thigh' + s] = xf('thigh' + s, hp, kn); pose['shin' + s] = xf('shin' + s, kn, an)
            rh, rt = rest['foot' + s]; dv = np.array([rt[0] - rh[0], -(rt[1] - rh[1])], float)
            pr = math.radians(pit)
            if abs(f[0]) > .3: dv = rot(dv, np.zeros(2), pit * np.sign(f[0]) * abs(f[0]))
            else: dv = dv * (1 + .55 * math.sin(-pr) * np.sign(f[1]) * 1.0)  # toes tip up / heel lifts, seen front or back on
            pose['foot' + s] = xf('foot' + s, an, an + dv * np.array([1, .96]))
            # arms: opposite leg; hands trail the elbow
            c_ = math.cos(2 * math.pi * (q + .5 - .04)); sw = math.radians(-3 + (17 if c_ > 0 else 21) * c_ * ARM_SW)
            ab = math.radians(USER.get('arm_out', 9)); el = sw + math.radians(16 + 11 * math.cos(2 * math.pi * (q + .5 - .10)))
            qA = arms[s][2]; lim = USER.get('shoulder', 56) if abs(r[0]) > .9 else (USER.get('shoulder_far', 30) if (near and s != near) else USER.get('shoulder_near', 48))
            SS = USER.get('side_sh', {}).get(v, [CX - 11 if v == 'E' else CX + 14, 89 + DY])
            px = CX + qA['side'] * min(abs(qA['hang'] - CX), lim) if not side_view else SS[0]
            if side_view and s != near: px += 4 * np.sign(f[0])
            sh = ch(body(px - (qA['side'] * 7 if not side_view else 0), (97 + DY) if not side_view else SS[1] - 8))
            sh = sh + scr((f[0] * 6 * c_, f[1] * 6 * c_, 0))
            D = lambda an_, ab_: scr((f[0] * math.sin(an_) + r[0] * sg * math.sin(ab_), f[1] * math.sin(an_) + r[1] * sg * math.sin(ab_), -math.cos(an_) * math.cos(ab_)))
            e1 = sh + 58 * D(sw, ab); e2 = e1 + 88 * D(el, ab * .35)
            aw = USER.get('side_arm_wid', 1.25) if side_view else 1.
            pose['arm' + s] = xf('arm' + s, sh, e1, aw); pose['fore' + s] = xf('fore' + s, e1, e2, aw)
            if not side_view:
                fp = ch(body(qA['piv'], 80 + DY)); ang = qA['side'] * (USER.get('flap', 50) + 4 * math.sin(tw * 1 - .8 * sg) + 7 * math.sin(sw)); dv = np.array([qA['side'] * 30 * .97, 0.]); pose['flap' + s] = xf('flap' + s, fp, fp + rot(dv, np.zeros(2), -ang))
            # cloak follows the thigh, a beat late
            g_ = G.leg(q - .06); kfl, kul = ik(g_[3], G.hiph(ph - .06), g_[0], g_[1]); th = math.atan2(kfl - g_[3], G.hiph(ph - .06) - kul)
            top = body(jx[s], 190); dr = Pj(math.sin(th * SK) * 110, -math.cos(th * SK) * 110, 0)
            drag = np.array([-f[0] * 7, 0]); pose['skirt' + s] = xf('skirt' + s, ch(top), ch(top) + dr + drag + np.array([2.2 * math.sin(2 * tw - 1 + sg), 0]))
        for L in layers:
            acc = np.zeros((L['_W'].shape[0], 2))
            for k, b in enumerate(L['_b']):
                h, xa, ya = pose[b]; acc += L['_W'][:, k:k + 1] * (h + L['_l'][:, k, :1] * xa + L['_l'][:, k, 1:] * ya)
            X = acc[:, 0] * 2 + W; Y = H * 2 - (acc[:, 1] + 70) * 2
            L['pos'].append(np.round(np.stack([X, Y], 1), 1).ravel().tolist())
    for L in layers:
        for k in [k for k in L if k[0] == '_']: del L[k]
    json.dump(dict(dir=v, n=N, layers=layers), open(f'{OUT}/{v}.json', 'w'), separators=(',', ':'))


for v in a.dirs.split(','): build(v)
print('poses written', OUT)
