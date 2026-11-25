"""Compose sample videos: roof camera (with V's projected box) | top-down camera (role boxes), plus a status bar.
Writes videos/web/<scene>.webm (VP8, 10 fps) and a poster jpg. Usage: compose.py <scene> [<scene> ...]"""
import json, math, os, sys
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

V = os.path.dirname(os.path.abspath(__file__))
TL = json.load(open(os.path.join(V, 'timeline.json')))
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
font, fontb, fonts = ImageFont.truetype(F, 17), ImageFont.truetype(FB, 17), ImageFont.truetype(F, 14)
PW, PH, BAR = 640, 360, 64
COL = {'ego': (57, 135, 229), 'conflict': (235, 104, 52), 'peer': (27, 175, 122), 'occ': (237, 161, 0)}
COND = {'C1': 'C1  hidden from ego, seen by exactly one peer, interacting',
        'C2': 'C2  hidden from ego, seen by two peers', 'C3': 'C3  visible to the ego',
        'C4': 'C4  hidden, single peer, but not interacting', 'C0': 'C0  hidden, no peer sees it',
        'bg': 'not interacting with the ego yet', 'none': 'V not in range'}
T_CONF = 11.0
FFMPEG = os.environ.get('FFMPEG', 'ffmpeg')


def corners(x, y, yaw_deg, hl, hw):
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    pts = [(hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw)]
    return [(x + c * a - s * b, y + s * a + c * b) for a, b in pts]


def top_px(cam, x, y):
    mpp = 2 * cam['z'] * math.tan(math.radians(cam['fov'] / 2)) / cam['w']
    u = cam['w'] / 2 + (y - cam['cy']) / mpp
    v = cam['h'] / 2 - (x - cam['cx']) / mpp
    return u * PW / cam['w'], v * PH / cam['h']


def roof_project(ego, pts3, fov=100.0, w=960, h=540, cam_h=1.9, pitch=-2.0):
    ex, ey, eyaw = ego
    c, s = math.cos(math.radians(eyaw)), math.sin(math.radians(eyaw))
    f = w / (2 * math.tan(math.radians(fov / 2)))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    out = []
    for X, Y, Z in pts3:
        dx, dy, dz = X - ex, Y - ey, Z - cam_h
        fx, ry = c * dx + s * dy, -s * dx + c * dy          # forward, right (UE left-handed)
        fx2, dz2 = cp * fx - sp * dz, sp * fx + cp * dz       # pitch about the right axis
        if fx2 < 1.0:
            return None
        out.append(((w / 2 + f * ry / fx2) * PW / w, (h / 2 - f * dz2 / fx2) * PH / h))
    return out


def compose(scene):
    raw = os.path.join(V, 'raw', scene)
    tr = json.load(open(os.path.join(raw, 'track.json')))
    cam, ext, roles = tr['cam']['top'], tr['ext'], tr['roles']
    lab = {r['count']: r for r in TL[scene]['frames']}
    os.makedirs(os.path.join(V, 'web'), exist_ok=True)
    out = os.path.join(V, 'web', scene + '.mp4')
    wr = subprocess.Popen([FFMPEG, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s',
                           '%dx%d' % (2 * PW, PH + BAR), '-r', '10', '-i', '-', '-c:v', 'libx264', '-preset', 'slow',
                           '-crf', '27', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    poster, best = None, -1
    vcounts = []
    mid = None
    for row in tr['track']:
        c = row['count']
        if c % 2 or c < 20:
            continue
        a = os.path.join(raw, 'roof', '%08d.png' % row['world_frame'])
        b = os.path.join(raw, 'top', '%08d.png' % row['world_frame'])
        if not (os.path.isfile(a) and os.path.isfile(b)):
            continue
        L = lab.get(c)
        roof = Image.open(a).convert('RGB').resize((PW, PH), Image.BILINEAR)
        top = Image.open(b).convert('RGB').resize((PW, PH), Image.BILINEAR)
        dt = ImageDraw.Draw(top)
        for name, (x, y, yaw) in row['roles'].items():
            kind = 'ego' if name == 'ego' else 'conflict' if name == 'conflict' else \
                'peer' if name in roles['peers'] else 'occ'
            hl, hw = ext[name]
            poly = [top_px(cam, *p) for p in corners(x, y, yaw, hl + 0.4, hw + 0.4)]
            dt.polygon(poly, outline=COL[kind], width=3)
            tag = {'ego': 'ego', 'conflict': 'V', 'peer': 'peer', 'occ': ''}[kind]
            if tag:
                u, v = top_px(cam, x, y)
                dt.text((u + 14, v - 10), tag, font=fontb, fill=COL[kind], stroke_width=3, stroke_fill=(20, 20, 20))
        # V's box projected into the roof camera
        x, y, yaw = row['roles']['conflict']
        hl, hw = ext['conflict']
        base = corners(x, y, yaw, hl, hw)
        pts = [(px, py, z) for z in (0.0, 1.5) for px, py in base]
        pr = roof_project(row['roles']['ego'], pts)
        hidden = L is not None and L['ego_pts'] < 3
        if pr is not None and all(-200 < u < PW + 200 and -200 < v < PH + 200 for u, v in pr):
            dr = ImageDraw.Draw(roof)
            us, vs = [p[0] for p in pr], [p[1] for p in pr]
            box = [max(0, min(us)), max(0, min(vs)), min(PW - 1, max(us)), min(PH - 1, max(vs))]
            if box[2] > box[0] and box[3] > box[1]:
                dash(dr, box, COL['conflict'])
                dr.text((box[0], max(0, box[1] - 22)), 'V hidden' if hidden else 'V', font=fontb,
                        fill=COL['conflict'], stroke_width=3, stroke_fill=(20, 20, 20))
        frame = Image.new('RGB', (2 * PW, PH + BAR), (24, 26, 30))
        frame.paste(roof, (0, 0))
        frame.paste(top, (PW, 0))
        d = ImageDraw.Draw(frame)
        d.text((10, 8), 'Ego roof camera (LiDAR position)', font=fonts, fill=(255, 255, 255), stroke_width=2,
               stroke_fill=(0, 0, 0))
        d.text((PW + 10, 8), 'Top-down view', font=fonts, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        t = c * 0.05
        ttc = T_CONF - t
        d.text((12, PH + 8), 't = %4.1f s   %s' % (t, ('conflict in %.1f s' % ttc) if ttc > 0 else 'after the conflict'),
               font=font, fill=(230, 230, 230))
        if L is not None:
            cond = L['cond']
            col = (235, 104, 52) if cond == 'C1' else (200, 200, 200)
            d.text((12, PH + 34), 'V: ' + COND.get(cond, cond), font=fontb if cond == 'C1' else font, fill=col)
            d.text((PW + 330, PH + 8), 'ego LiDAR points on V: %d' % L['ego_pts'], font=font, fill=(230, 230, 230))
            d.text((PW + 330, PH + 34), 'peers that see V: %d' % L['n_peers'], font=font, fill=(230, 230, 230))
            if cond == 'C1' and L['ego_pts'] == 0 and c > best:
                poster, best = frame.copy(), c
        if c == 172:
            mid = frame.copy()
        wr.stdin.write(np.asarray(frame, dtype=np.uint8).tobytes())
        vcounts.append(c)
    wr.stdin.close()
    wr.wait()
    if poster is None:
        poster = mid if mid is not None else frame
    poster.save(os.path.join(V, 'web', scene + '.jpg'), quality=82)
    fj = os.path.join(V, 'web', 'frames.json')
    allf = json.load(open(fj)) if os.path.isfile(fj) else {}
    allf[scene] = {'fps': 10, 'counts': vcounts}
    json.dump(allf, open(fj, 'w'))
    print(scene, os.path.getsize(out) // 1024, 'KB', len(vcounts), 'frames')


def dash(dr, box, col, n=8):
    x0, y0, x1, y1 = box
    for (a, b) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        k = max(1, int(L / n))
        for i in range(0, k, 2):
            p0 = (a[0] + (b[0] - a[0]) * i / k, a[1] + (b[1] - a[1]) * i / k)
            p1 = (a[0] + (b[0] - a[0]) * min(i + 1, k) / k, a[1] + (b[1] - a[1]) * min(i + 1, k) / k)
            dr.line([p0, p1], fill=col, width=3)


if __name__ == '__main__':
    for s in sys.argv[1:]:
        compose(s)
