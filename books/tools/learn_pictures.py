"""Build one 1200x630 hero picture per Parents' Corner page (and a 600x315 card thumb).
# Source art: approved email and story art (set E below). Run: python3 learn_pictures.py learn_pictures.json
Art comes only from approved Squish art already used on the site and in emails."""
import sys, json, numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage as ndi

E = Path('/home/claude/emailpics/art'); A = Path('/home/claude/sq/docs/books/assets')
OUT = A / 'learn'; OUT.mkdir(exist_ok=True)
W, H = 1200, 630

def load(name):
    p = E / name if (E / name).exists() else A / name
    return Image.open(p).convert('RGBA')

def cutout(name):
    im = load(name)
    a = np.array(im)
    if a[..., 3].min() < 250:  # already transparent: trim clear and white margins
        keep = (a[..., 3] > 20) & (a[..., :3].min(axis=2) < 240)
        ys, xs = np.where(keep)
        return im.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))
    rgb = a[..., :3].astype(int)
    white = (rgb.min(axis=2) > 235)
    lab, _ = ndi.label(white)
    edge = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bg = np.isin(lab, list(edge))
    bg = ndi.binary_erosion(~bg, iterations=1)  # keep a hair inside the outline
    alpha = (bg * 255).astype(np.uint8)
    alpha = np.array(Image.fromarray(alpha).filter(ImageFilter.GaussianBlur(0.8)))
    a[..., 3] = alpha
    im = Image.fromarray(a)
    return im.crop(im.getbbox())

def scene(name, top=None):
    im = load(name)
    if im.size == (680, 680):  # story pages with words at the top
        a = np.array(im.convert('RGB')).astype(int)
        dark = (a.sum(axis=2) < 360) & (a[..., 2] > a[..., 0] + 25)  # navy words, not brown hair
        rows = np.where(dark[:300, 60:620].sum(axis=1) > 3)[0]
        t = (rows.max() + 14) if len(rows) else 0
        im = im.crop((0, t if top is None else top, 680, 680))
    return im

def rounded(im, size, r=36):
    im = fit(im, size)
    m = Image.new('L', size, 0); ImageDraw.Draw(m).rounded_rectangle((0, 0, size[0]-1, size[1]-1), r, fill=255)
    out = Image.new('RGBA', size); out.paste(im, (0, 0), m); return out

def fit(im, size):  # cover-crop, keep the bottom (characters sit low)
    sw, sh = size; r = max(sw / im.width, sh / im.height)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.LANCZOS)
    x = (im.width - sw) // 2; y = max(0, (im.height - sh) * 2 // 3)
    return im.crop((x, y, x + sw, y + sh))

def shadow(canvas, box, r=36):
    s = Image.new('RGBA', canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(s).rounded_rectangle((box[0]+6, box[1]+10, box[2]+6, box[3]+10), r, fill=(40, 30, 90, 60))
    canvas.alpha_composite(s.filter(ImageFilter.GaussianBlur(12)))

PAL = dict(potty='#FFF1C9', bedtime='#DCD6FF', routines='#FFE2C7', feelings='#FFD9E4', reading='#D8F0FF',
           health='#D7F5E3', play='#FFF0B8', holidays='#FFE0CC', hub='#EDE7FF', printables='#E3F6FF',
           safety='#FFE3D6', manners='#E6F7D9')

def bg(color):
    c = Image.new('RGBA', (W, H), color)
    d = ImageDraw.Draw(c)
    rgb = Image.new('RGB', (1, 1), color).getpixel((0, 0))
    lite = tuple(min(255, v + 18) for v in rgb) + (255,)
    for i, (x, y, r) in enumerate([(1080, 90, 150), (160, 560, 120), (900, 600, 90), (60, 60, 70)]):
        d.ellipse((x-r, y-r, x+r, y+r), fill=lite)
    return c

def place(c, im, cx, by, h):
    if im.width / im.height < 0.6: h = min(h * 1.45, by - 20)
    r = h / im.height; im = im.resize((round(im.width * r), round(h)), Image.LANCZOS)
    x = int(cx - im.width / 2); y = int(by - im.height)
    sh = Image.new('RGBA', c.size); ImageDraw.Draw(sh).ellipse((x + im.width*0.15, by - 14, x + im.width*0.85, by + 12), fill=(40, 30, 90, 45))
    c.alpha_composite(sh.filter(ImageFilter.GaussianBlur(6))); c.alpha_composite(im, (x, y))

def build(key, color, scene_name=None, poses=(), row=None):
    c = bg(PAL.get(color, color))
    if scene_name:
        box = (40, 40, 800, 590); shadow(c, box)
        c.alpha_composite(rounded(scene(scene_name), (box[2]-box[0], box[3]-box[1])), box[:2])
        if poses:
            place(c, cutout(poses[0]), 1000, 585, 400)
    elif row:
        n = len(row); h = 330 if n <= 3 else (280 if n <= 4 else 230)
        for i, p in enumerate(row):
            place(c, cutout(p), W * (i + 0.5) / n, 470 + (i % 2) * 90, h)
    c = c.convert('RGB')
    c.save(OUT / f'{key}.jpg', quality=84, optimize=True, progressive=True)
    c.save(OUT / f'{key}.webp', quality=80)
    t = c.resize((600, 315), Image.LANCZOS); t.save(OUT / f'{key}-card.webp', quality=78)

if __name__ == '__main__':
    spec = json.load(open(sys.argv[1]))
    for key, s in spec.items():
        build(key, s['color'], s.get('scene'), tuple(s.get('poses', ())), s.get('row'))
        print('ok', key)
