"""Wrap a character's 8 sprite sheets in Mara's approved steering page (same page, his sheets).
usage: python pack_html.py <id> "<Name>" <pronoun> <date>"""
import sys, re, base64, os
cid, name, pro, date = sys.argv[1:5]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
s = open(f'{ROOT}/src/MARA_STEER.html', encoding='utf-8').read()
for v in ['E', 'SE', 'S', 'SW', 'W', 'NW', 'N', 'NE']:
    b = 'data:image/webp;base64,' + base64.b64encode(open(f'{ROOT}/out/{cid}/{v}.webp', 'rb').read()).decode()
    s, n = re.subn(r'"%s\.webp": "data:image/webp;base64,[A-Za-z0-9+/=]+"' % v, lambda m: f'"{v}.webp": "{b}"', s); assert n == 1, v
s = s.replace('<title>Walk Mara</title>', f'<title>Walk {name}</title>').replace('Loading Mara…', f'Loading {name}…').replace('Interactive walk test for Mara,', f'Interactive walk test for {name},')
s = s.replace('Drag the stick to walk her', f'Drag the stick to walk {pro}').replace('to steer her in', f'to steer {pro} in')
out = f'{ROOT}/out/{cid.upper()}_WALK_STEER_ME_{date}.html'; open(out, 'w', encoding='utf-8').write(s); print(out, len(s))
