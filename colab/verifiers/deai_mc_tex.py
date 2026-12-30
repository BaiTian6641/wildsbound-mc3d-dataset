"""Wildsbound De-AI deterministic pixel painters and face-aware texture audit (MIT-NC).

Each stroke has a pigment index and an independently specified relief. There is
no photo/noise input. Coordinates are in texels from the top left. Normals are
OpenGL (+Y). All maps are uint8, with albedo and emission in sRGB.
"""
from dataclasses import dataclass
import random

import numpy as np
from PIL import Image, PngImagePlugin


@dataclass(frozen=True)
class Recipe:
    colors: str
    roughness: tuple
    metallic: tuple
    limit: float
    extra_steps: tuple = ()

    @property
    def palette(self):
        return np.array([tuple(bytes.fromhex(c)) for c in self.colors.split()], np.uint8)

    @property
    def steps(self):
        return np.array(tuple(range(7)) + self.extra_steps, np.int16)


# The first seven chips form a hue-shifted ramp. Accents map to a value
# step on the same ramp for the quiet-area test (lichen, ochre, bounce).
MATTE = ((205, 239), (0, 0))
SATIN = ((123, 163), (21, 56))
STEEL = ((62, 96), (210, 239))
RECIPES = {
    'dragon_scale': Recipe('50182e 721c36 93243a b3323b cf473c e86945 f98755', *SATIN, 48),
    'plum': Recipe('411b36 552042 742954 923961 af4b6c cf6a74 e68975', *SATIN, 48),
    'olive': Recipe('22302e 2e4334 42583b 586e3c 758649 929953 a8a055', *SATIN, 48),
    'oak_wood': Recipe('5b3923 70432a 825031 915f37 a16e41 b07b49 bc8951', *MATTE, 34),
    'tanned_leather': Recipe('583133 683831 7b4638 8c5641 9e694b af7a54 be8e63', *MATTE, 38),
    'dungeon_stone_floor': Recipe('414957 4b5361 545f6c 606a75 707881 797f84 85878c '
                                  '736f71 5f5e63 404f45 506545 657949 808951',
                                  *MATTE, 25, (3, 2, 0, 2, 4, 6)),
    'dungeon_ashlar_wall': Recipe('343946 404655 4e5363 5c6473 6a7280 777f88 888c91 '
                                  '716b6a 5f5b60 36453d 465941 5c7146 788552',
                                  *MATTE, 35, (4, 2, 1, 2, 4, 5)),
    'forged_metal': Recipe('2a243e 353551 464b67 58617d 798caa a5c2d7 d0e6f4 845765',
                           *STEEL, 45, (3,)),
    'honed_blade': Recipe('352c49 414060 607292 869eb9 a9c8db cde8f0 dff1ff 996c73',
                          *STEEL, 45, (2,)),
    'brass': Recipe('502a36 81412f aa592c ce8036 e7a947 f5cd71 fff0bd b65e39',
                    *STEEL, 45, (2,)),
    'obsidian_horn': Recipe('201a31 2b233e 38304c 423c5d 575071 706787 89778c 74536b',
                            (142, 177), (0, 0), 40, (4,)),
    'ember': Recipe('782538 b64127 ea6426 fa9428 ffbc3a ffe77b fffacd',
                    (84, 112), (0, 0), 100),
    # MH Wilds Dark-Gothic (Gogmazios) & Sacred-Bone (Zoh Shia) Art-First Recipes
    # Deliberately exempt from METALS high-delta_L bleaching so dark oiled iron stays dark!
    'pitch_tar': Recipe('0c0d14 10111a 161724 1d1f30 25283c 2f324a 3a3e58',
                        (38, 56), (10, 25), 26),
    'oiled_iron': Recipe('121319 1a1d26 242936 313847 414a5c 545f73 6d788c 3b302a',
                         (95, 145), (160, 210), 42, (3,)),
    'abyss_indigo': Recipe('0b1020 111830 182344 20305a 2b3f73 39518c 4c67a6 2a2438',
                           (128, 178), (20, 68), 45, (3,)),
    'tarnished_gold': Recipe('2b1f14 402e1c 594025 75542f 946d3b b5894b d4aa63 4a301e',
                             (82, 130), (180, 228), 55, (2,)),
    'charred_leather': Recipe('16141a 201d24 2b2730 37323c 443e48 534c57 635b66',
                              *MATTE, 32),
    'alabaster_bone': Recipe('70748c 8c91a8 a9aec2 c3c7d6 d9dce4 eaebe8 f5f3ec 9c98b0',
                             (198, 236), (0, 0), 58, (3,)),
    'volcanic_obsidian': Recipe('0a0b12 121420 1b1e30 262b42 343b57 444e70 59658c 2d2240',
                                (152, 205), (0, 0), 42, (3,)),
    'wylk_radiance': Recipe('161a38 252e66 3a4b99 586ec9 7e96e8 aec2fa dce6ff',
                            (84, 122), (0, 0), 100),
    'furnace_ember': Recipe('2e0d0c 5c1812 8f2b16 c44b1a e67824 f7ab40 ffe08a',
                            (84, 120), (0, 0), 100),
    'soul_sulphur': Recipe('162922 254a3c 3c755e 5ca384 88cfa9 b9edd0 e2fff0',
                           (84, 120), (0, 0), 100),
}
METALS = {'forged_metal', 'honed_blade', 'brass'}
EMISSIVES = {'ember', 'wylk_radiance', 'furnace_ember', 'soul_sulphur'}
MATTE_FACES = {'oak_wood', 'tanned_leather', 'charred_leather', 'dungeon_stone_floor',
               'dungeon_ashlar_wall', 'dragon_scale', 'olive', 'plum', 'alabaster_bone'}
LIGHT = {'up': .8, 'south': .1, 'west': -.25, 'east': -.48, 'north': -.78, 'down': -1.1}
CHANNELS = ('albedo', 'normal', 'roughness', 'metallic', 'height', 'emissive')


@dataclass
class Tile:
    material: str
    maps: dict
    # A brass inlay uses the same UVs as its substrate. It occupies distinct texels.
    inlay: np.ndarray
    periodic: bool = False

    @property
    def size(self):
        return self.maps['height'].shape[::-1]

    def save(self, directory):
        from pathlib import Path
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        for k, v in self.maps.items():
            save_channel(out / (k + '.png'), k, v)


def save_channel(path, channel, pixels):
    """Tag color images as sRGB. Keep scalar and vector maps untagged."""
    info = PngImagePlugin.PngInfo()
    if channel in ('albedo', 'emissive'):
        info.add(b'sRGB', bytes([0]))
    Image.fromarray(pixels).save(path, pnginfo=info)


def isolated(pixels, threshold=12):
    """All valid four-neighbors differ by more than threshold in at least one channel."""
    p = pixels.astype(np.int16)
    mask = np.ones(p.shape[:2], bool)
    if mask.size == 1:
        return ~mask
    for axis in (0,1):
        a, selected = p.swapaxes(0,axis), mask.swapaxes(0,axis)
        far = abs(a[1:]-a[:-1]) > threshold
        if far.ndim == 3:
            far = far.any(axis=-1)
        selected[1:] &= far
        selected[:-1] &= far
    return mask


def neighbors(y, x, h, w):
    return [(j, i) for j, i in ((y,x-1), (y,x+1), (y-1,x), (y+1,x))
            if 0 <= i < w and 0 <= j < h]


def normals(height, periodic=False):
    """Pixel-centered derivatives. Never sample the next island in the atlas."""
    p = np.pad(height.astype(float), 1, mode='wrap' if periodic else 'edge')
    # A one-texel Sobel footprint restrains crossed gradients at stair corners.
    du, dv = p[:,2:]-p[:,:-2], p[2:]-p[:-2]
    dx = (du[:-2]+du[2:]+2*du[1:-1])/4
    dy = (dv[:,:-2]+dv[:,2:]+2*dv[:,1:-1])/4
    n = np.stack([-dx*.025, dy*.025, np.ones_like(dx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    out = np.rint(127.5*(n+1)).astype(np.uint8)
    # Merge quantization ties along exactly alternating diagonals. Preserve
    # the neighboring unit vector rather than changing RGB independently.
    for _ in range(12):
        keys = _rgb_key(out)
        hits = checker(np.pad(keys, ((0,1),(0,1)), mode='wrap') if periodic else keys)
        tips = isolated(out)
        if not hits.any() and not tips.any():
            return out
        y,x = np.nonzero(hits)
        out[y,x] = out[y,(x+1)%out.shape[1]]
        for y,x in zip(*np.nonzero(tips)):
            v = out[y,x].astype(int)
            best = min(neighbors(y,x,*height.shape), key=lambda q: abs(out[q]-v).max())
            out[y,x] = out[best]
    raise ValueError('Unresolved normal quantization')


def checker(a):
    """Strict AB/BA, even for adjacent ramp colors."""
    p, q, r, s = a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]
    return (p == s) & (q == r) & (p != q)


def singles(a):
    """No identical four-connected neighbor (including at the island edge)."""
    solo = np.ones(a.shape, bool)
    for axis in (0, 1):
        b, mask = a.swapaxes(0, axis), solo.swapaxes(0, axis)
        unlike = b[1:] != b[:-1]
        mask[:-1] &= unlike
        mask[1:] &= unlike
    if a.size == 1:
        solo[:] = False
    return solo


def cluster(codes, height, periodic=False):
    """Join clipped brush tips to a nearby stroke. Copy the relief with the pigment."""
    h, w = codes.shape
    for _ in range(24):
        checks = checker(np.pad(codes, ((0,1),(0,1)), mode="wrap") if periodic else codes)
        lone = singles(codes)
        if not checks.any() and not lone.any():
            return
        for y, x in zip(*np.nonzero(checks)):
            # At a wrapped corner, connect the replacement *inside* the
            # tile too. Otherwise the isolated tip will undo this repair.
            if x == w-1:
                codes[y, -2:], height[y, -2:] = codes[y, 0], height[y, 0]
            else:
                codes[y, x], height[y, x] = codes[y, x+1], height[y, x+1]
        for y, x in zip(*np.nonzero(lone)):
            options = neighbors(y, x, h, w)
            j, i = min(options, key=lambda p: abs(int(codes[p])-int(codes[y, x])))
            codes[y, x], height[y, x] = codes[j, i], height[j, i]
    raise ValueError('Unresolved brush intersection')


def channels(material, codes, height, periodic=False):
    """The high bit selects gilt. Derive surface response from material and relief."""
    cluster(codes, height, periodic)
    cluster(height, height, periodic)
    gilt = codes >= 128
    h, w = height.shape
    color = np.full((h, w, 4), 255, np.uint8)
    rough, metal = np.zeros_like(height), np.zeros_like(height)
    for name, mask in ((material, ~gilt), ('brass', gilt)):
        r = RECIPES[name]
        color[mask, :3] = r.palette[codes[mask] % 128]
        # Recesses hold oxide and dirt. Polished ridges are smoother.
        wear = np.clip((height[mask].astype(float)-121)/14, 0, 1)
        for dst, (low, high), amount in [(rough, r.roughness, 1-wear), (metal, r.metallic, wear)]:
            dst[mask] = np.rint(low + (high-low)*amount)
    emission = np.zeros((h, w, 3), np.uint8)
    if material in EMISSIVES:
        emission[:] = color[:, :, :3]
    maps = dict(albedo=color, normal=normals(height, periodic), height=height,
                roughness=rough, metallic=metal, emissive=emission)
    return Tile(material, maps, gilt, periodic)


class Brush:
    def __init__(self, w, h, side, seed):
        if w <= 0 or h <= 0:
            raise ValueError('A face must contain at least one texel')
        self.w, self.h = w, h
        self.rng = random.Random(seed)
        self.light = LIGHT[side]
        self.y, self.x = np.indices((h, w))
        self.u, self.v = (self.x+.5)/w, (self.y+.5)/h
        self.tone = np.zeros((h, w), np.uint8)
        self.height = np.full((h, w), 128, np.uint8)

    def volume(self, field, relief):
        self.tone[:] = np.clip(np.rint(field+self.light), 1, 5)
        self.height[:] = np.rint(128+relief)

    def dab(self, mask, tone, height):
        self.tone[mask], self.height[mask] = tone, height

    def stamp(self, x, y, pattern, ink, wrap=False):
        """A glyph can carry absolute (pigment,height) or relative offsets."""
        for j, row in enumerate(pattern):
            for i, mark in enumerate(row):
                if mark == '.':
                    continue
                tx, ty = x+i, y+j
                if wrap:
                    tx, ty = tx % self.w, ty % self.h
                if not (0 <= tx < self.w and 0 <= ty < self.h):
                    continue
                shade, level = ink[mark]
                if mark in '+-':
                    shade = max(1, min(5, int(self.tone[ty,tx])+shade))
                    level += int(self.height[ty,tx])
                self.tone[ty,tx], self.height[ty,tx] = shade, level

    def finish(self, mat, periodic=False):
        return channels(mat, self.tone, self.height, periodic)


SOFT = {'+': (1, 2), '-': (-1, -2)}


def dragon_scale(w, h, seed=0, side='south', variant='crimson', window=None, inlay=None):
    """One directional sweep. Optional window=(left,top,full_w,full_h) joins panels."""
    mat = {'crimson': 'dragon_scale', 'plum': 'plum', 'olive': 'olive'}[variant]
    ox, oy, W, H = window or (0, 0, w, h)
    if not (0 <= ox <= W-w and 0 <= oy <= H-h):
        raise ValueError('Panel is outside its painting window')
    b = Brush(W, H, side, seed)
    u, v = b.u, b.v
    sweep = .83 - .72*u - 1.1*v + .30*np.cos(3.8*u+v-.9) + .20*np.sin(7*v-2*u)
    strength = .78 if min(W, H) < 12 else 1.26 if window else 1.55
    b.volume(3.25+strength*sweep, 2.5*sweep)
    if min(W, H) < 5:
        pass  # Just the sweep across very narrow facets.
    elif min(W, H) < 12:
        b.stamp(W//4-1, H//4-1, ('.+++', '++..', '...-', '.---'), SOFT)
        if H >= 9:
            b.stamp(W//2-1, 2*H//3-1, ('++..', '...-', '.---'), SOFT)
    else:
        # A crown and a lip share a gesture, never a closed perimeter.
        crests = [('.+++..','++....','.....-','...---'),
                  ('..++..','.++...','....--','..---.'),
                  ('.+++..','....-.','..---.'),
                  ('..++..','.++...','.....-','....--','..---.')]
        # Read the original sweep at intersections so layers never stack offsets.
        base = b.tone.copy()
        for row, y in enumerate(range(-1, H, 5)):
            x = (-3 if row % 2 else 0) + b.rng.randrange(-1, 2)
            while x < W:
                yy = y+b.rng.randrange(2)
                glyph = b.rng.choice(crests)
                if b.rng.random() < .86:
                    b.stamp(x, yy, glyph, SOFT)
                if side in ('up', 'south', 'west') and yy < H*.34 and x < W*.62 and x >= 0:
                    if b.rng.random() < .42:
                        b.stamp(x+2, yy, ('**',), {'*': (6, 135)})
                x += b.rng.randrange(6, 10)
        ordinary = b.tone != 6
        delta = b.tone.astype(int)-base
        b.tone[ordinary] = (base + np.clip(delta, -1, 1))[ordinary]
    if inlay is not None:
        inlay(b)
    region = np.s_[oy:oy+h, ox:ox+w]
    return channels(mat, b.tone[region].copy(), b.height[region].copy())


def oak_wood(w, h, seed=0, side='south', vertical=None):
    """Saw along the beam. Short cross-grain cuts are reserved for plank ends."""
    upright = h > w if vertical is None else vertical
    if upright:
        w, h = h, w
    b = Brush(w, h, side, seed)
    r = b.rng
    swell = .62*np.cos(3.3*b.v + .9*b.u) + .38*np.sin(6*b.u+4*b.v)
    b.volume(3.1+swell, swell*1.5)
    y = 0
    while y < h:
        stop = min(h, y + r.randint(7, 11))
        if h-stop < 5:
            stop = h
        for _ in range(max(1, (stop-y)*w//23)):
            x, j = r.randrange(-1, w), r.randrange(y, stop)
            line = r.choice([('+++..', '.++++'), ('..+++', '+++..'), ('+++.','..++'), ('++++',)])
            if r.randrange(2):
                line = tuple(s.replace('+','-') for s in line)
            b.stamp(x, j, line, SOFT)
        if stop-y >= 6 and w >= 16 and r.random() < .67:
            b.stamp(r.randrange(1, w-9), y+1,
                    ('...+++..', '.++----.', '--.00.--', '..---...'), dict(SOFT, **{'0': (0, 123)}))
        if w > 24 and h > 10:
            joint = r.randrange(4, w-4)
            b.dab((b.x == joint) & (b.y >= y) & (b.y < stop), 0, 122)
        if stop < h:
            b.dab(b.y == stop, 0, 121)
            b.dab((b.y == stop) & (np.sin(.49*b.x+stop) > .45), 1, 123)
        y = stop+1
    if upright:
        b.tone, b.height = b.tone.T.copy(), b.height.T.copy()
    return b.finish('oak_wood')


def tanned_leather(w, h, seed=0, side='south', variant='saddle', roll=False, stitch=True,
                   roll_offset=None):
    """Tension comes out of the seam. Linen sits just inside the hem."""
    b = Brush(w, h, side, seed)
    mid = {'saddle': 3, 'waxed': 4, 'strap': 1.75}[variant]
    fold = .65 - 1.35*(b.u-.3)**2 - 1.65*(b.v-.3)**2 - .44*b.v
    b.volume(mid+fold, 3*fold)
    if roll_offset is not None:
        # Continuous cylindrical shading across panels interrupted by straps.
        form = 1.25 - 4.25*(b.v-.32)**2
        b.volume(mid-.7+form, 2*form)
        for x,y,glyph in [(2, 3, ('..ppp', 'cc...')), (13, 4, ('...ppp', '.ppccc', 'cc....')),
                          (29,1,('pppp.', '..ccc'))]:
            b.stamp(x-roll_offset, y, glyph, {'p': (5,131), 'c': (3,125)})
    elif roll and min(w, h) >= 6:
        b.stamp((w-11)//2, (h-8)//2, ('..ccccccc..', '.c.......c.', 'c..ccccc..c',
                  'c.c.....c.c', 'c.c..cc.c.c', 'c..ccc..c.c', '.c.....cc..', '..ccccc....'),
                  {'c': (2, 123)})
    elif min(w, h) >= 5:
        ink = {'c': (max(0, int(mid)-1), 124), 'd': (max(0, int(mid)-2), 122),
               'p': (min(5, int(mid)+1), 132)}
        creases = [ ('.....cc.', '...dd.pp', '.cc..pp.', 'c..ppp..'),
                    ('..cc....', '....ddc.', '..pp..cc', '...pp...'),
                    ('....cc..', '..dd..pp', 'cc..cpp.', '...cpp..') ]
        anchors = [(.09,.22),(.59,.37),(.27,.62)]
        b.rng.shuffle(creases)
        for (x,y), pattern in zip(anchors[:min(3, 1+w*h//190)], creases):
            b.stamp(int(x*w)+b.rng.randint(-1,1), int(y*h), pattern, ink)
        if w >= 8:
            b.stamp(0, 0, ('www', 'ww.'), {'w': (min(6,int(mid)+2), 130)})
        if variant == 'strap' and h >= 2*w:
            b.dab((b.y+b.x//2) % 5 == 0, 0, 123)
        if stitch and w >= 9 and h >= 7:
            b.dab(b.y == h-1, max(1,int(mid)-2), 125)
            for x in range(2, w-2, 5):
                b.stamp(x, h-2, ('ss',), {'s': (6, 134)})
    return b.finish('tanned_leather')


def _stone(w, h, seed, side, wall, contacts, growth=()):
    b = Brush(w, h, side, seed)
    r = b.rng
    # Periodic value field. Offset courses wrap before the clipping rectangle.
    tau = 2*np.pi
    broad = .55*np.cos(tau*(b.u+b.v-.38)) - .37*np.cos(tau*(2*b.v-b.u))
    b.volume(3.05+broad, broad)
    nrow = max(1, round(h/(9 if wall else 12)))
    ncol = max(1, round(w/(19 if wall else 15)))
    if min(w,h) >= 14:
        nrow, ncol = max(2,nrow), max(2,ncol)
    y0 = r.randrange(max(1,h//nrow))
    for row in range(nrow):
        top = y0 + row*h//nrow
        depth = (row+1)*h//nrow-row*h//nrow
        start = r.randrange(max(1,w//ncol))
        cuts = [0] + [j*w//ncol+r.randint(-2,2) for j in range(1,ncol)] + [w]
        for left, right in zip(cuts, cuts[1:]):
            x0 = start+left
            span = right-left
            x, y = (b.x-x0) % w, (b.y-top) % h
            stone = (x < span) & (y < depth)
            chipped = (x+y <= 1) | ((x == span-1) & (y >= depth-2))
            if span >= 7 and depth >= 6:
                pitch = r.choice([-.45, .1, .45])
                field = .92 - x/span*.77 - y/depth + pitch + broad*.72
                b.tone[stone] = np.clip(np.rint(3+field[stone]+b.light), 1, 5)
                b.height[stone] = np.rint(129+field[stone])
            for _ in range(max(1, span*depth//40)):
                stamp = r.choice([('..dd', 'ddd.'), ('ddd.', '.ddd','..d.'),
                                  ('.dd..', 'ddddd'), ('..ddd','dddd.', 'dd...')])
                shade = r.choice([2, 3, 4, 5, 7, 8])
                b.stamp(x0+r.randrange(max(1,span-4)), top+r.randrange(max(1,depth-3)),
                        stamp, {'d': (shade, r.choice([127, 130]))}, wrap=True)
            seam = stone & (((x == 0) & (ncol > 1)) | ((y == 0) & (nrow > 1)))
            if ncol > 1 and nrow > 1:
                seam |= stone & chipped
            b.dab(seam, 1, 124)
            b.dab(seam & (np.cos(tau*(2*b.u+3*b.v)) > .45), 0, 121)
            b.dab(seam & (np.cos(tau*(3*b.u+b.v)) < -.43), 2, 125)
            if depth >= 6 and span >= 10 and r.random() < .22:
                b.stamp(x0+1, top+1, ('..cc', 'cc..', 'c...'), {'c': (1, 125)}, True)
    if w >= 12 and h >= 6:
        for _ in range(max(1, w*h//300)):
            # Irregular lichen follows a seam and extends onto both stones.
            x, y = r.randrange(w), y0+r.randrange(nrow)*h//nrow
            patch = r.choice([('....ll.', '..llmm.', '.llmmgg', '.mmgg..', 'ggg....'),
                              ('...aa..', '..alll.', '..llm..', 'llmm...', 'mmgg...', '..gg...'),
                              ('.ll....', 'llmm.ll', 'gmmmmm.', '..ggg..')])
            b.stamp(x-3, y-2, patch, {'g': (9, 128), 'm': (10, 131), 'l': (11, 133), 'a': (12, 135)}, True)
    if min(w,h) < 5 and max(w,h) < 9:
        b.tone[:] = b.tone.clip(2, 4)
    for x0, y0, x1, y1 in contacts:
        occluded = (b.x >= x0-1) & (b.x < x1+1) & (b.y >= y0-1) & (b.y < y1+1)
        b.tone[occluded] = np.maximum(0, b.tone[occluded].astype(int).clip(max=5)-1)
    for x,y in growth:
        b.stamp(x-4, y-2, ('.....ll..', '..alllmm.', '.llmmgggg', 'mmggg...g', 'gg.......'),
                {'g':(9,127), 'm':(10,130), 'l':(11,132), 'a':(12,134)})
    return b.finish('dungeon_ashlar_wall' if wall else 'dungeon_stone_floor',
                    periodic=not (contacts or growth))


def dungeon_stone_floor(w, h, seed=0, side='up', contacts=(), growth=()):
    return _stone(w, h, seed, side, False, contacts, growth)


def dungeon_ashlar_wall(w, h, seed=0, side='south'):
    return _stone(w, h, seed, side, True, ())


def forged_metal(w, h, seed=0, side='south', variant='iron', glint=True):
    """Only a turned edge carries a hard glint. Reflections never affect height."""
    mat = {'iron':'forged_metal', 'blade':'honed_blade', 'brass':'brass'}[variant]
    b = Brush(w, h, side, seed)
    lit = side in ('south', 'up', 'west')
    blade = mat == 'honed_blade'
    b.volume(3.12+.54*np.cos(3.5*b.u + 2.3*b.v), .8-1.8*b.v)
    bevel = (b.x == 0) if blade and w >= 4 else (b.y == 0)
    deep = (b.u*.37+b.v > 1.08) & (b.y > 0)
    if min(w,h) >= 5:
        b.dab(deep, 1, 125)
        b.dab(deep & (b.u+b.v > 1.68), 0, 124)
        b.dab((b.y == h-1) & (b.u > .48) & (b.u < .90), 7, 126)
        # Cold slash on the reflection plane, clipped before the lower bevel.
        p = b.x + .84*b.y - (.42*w+.32*h+b.rng.uniform(-.1,.1)*min(w,h))
        band = (b.v < .83) & (b.v > .10)
        if lit and glint and (mat != 'brass' or min(w,h) >= 7) and (not blade or w*h >= 100):
            b.dab(band & (abs(p) < max(1.7, .10*min(w,h))), 4, 129)
            b.dab(band & (abs(p) < max(1.0, .055*min(w,h))), 6, 129)
        if blade:
            b.dab((b.x == w-1) & (b.y > h*.12), 1 if w >= 9 else 2, 125)
            b.dab((b.x == 1) & (b.y < h*.62), 4, 131)
    if min(w,h) >= 2:
        b.dab(bevel, 4 if lit else 3, 131)
        if lit and glint and min(w,h) >= 3:
            b.dab(bevel & ((b.v if blade and w >= 4 else b.u) < (.76 if blade else .32)),
                  5 if mat == 'brass' else 6, 134)
    return b.finish(mat)


def honed_blade(w, h, seed=0, side='south'):
    return forged_metal(w, h, seed, side, 'blade')


def obsidian_horn(w, h, seed=0, side='south'):
    b = Brush(w, h, side, seed)
    u, v = (b.u, b.v) if h >= w else (b.v, b.u)
    ridge = u + .26*v + .10*np.cos(5*v+b.rng.random())
    fold = np.exp(-((ridge-.42)*5)**2) - .83*ridge
    b.volume(2.75+(1.28 if min(w,h)<8 else 1.65)*fold, 4*fold)
    if min(w,h) >= 6 and w*h >= 96:
        b.dab((ridge > .34) & (ridge < .49) & (v < .42), 5, 133)
        b.dab((ridge > .5) & (ridge < .67) & (v > .61), 7, 131)
        # Shallow growth marks break the long contour without a second highlight.
        for _ in range(max(1, w*h//82)):
            b.stamp(b.rng.randint(0,w-3), b.rng.randint(0,h-3),
                    b.rng.choice([('..--', '.--.'),('.++','++.'), ('---', '.--')]), SOFT)
    return b.finish('obsidian_horn')


def ember(w, h, seed=0, side='south'):
    b = Brush(w, h, side, seed)
    distance = abs(b.u-.5)*1.3 + abs(b.v-.54)*1.05
    b.tone[:] = np.clip(np.rint(7.5-6*distance), 0, 6)
    b.height[:] = np.rint(131-5*distance)
    return b.finish('ember')


PAINTERS = {f.__name__: f for f in (dragon_scale, oak_wood, tanned_leather, dungeon_stone_floor,
            dungeon_ashlar_wall, forged_metal, honed_blade, obsidian_horn, ember)}


def paint(material, width, height, seed=0, **options):
    return PAINTERS[material](width, height, seed=seed, **options)


def _rgb_key(color):
    c = color.astype(np.int32)
    return (c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]


def pixel_defects(pixels, channel, periodic=False):
    index = _rgb_key(pixels) if pixels.ndim == 3 else pixels
    solo = singles(index) if channel == 'albedo' else isolated(pixels)
    if periodic:
        index = np.pad(index, ((0,1),(0,1)), mode='wrap')
    return int(checker(index).sum()), int(solo.sum())


def _edge_test(rgb):
    """Count four-sided dark frames and white edge runs on diffuse surfaces."""
    dark = np.max(rgb, axis=2) <= 36
    frame = all(edge.all() for edge in (dark[0], dark[-1], dark[:,0], dark[:,-1]))
    white = np.min(rgb, axis=2) >= 220
    rims = sum(bool(edge.any()) for edge in (white[0], white[-1], white[:,0], white[:,-1]))
    return int(frame), rims


def audit_deai_textures(tiles, *, uvs=None, atlas=None):
    """Audit {face_id: Tile}. Pass matching UVs and reloaded PNGs for atlas checks.

    ΔL is the full range of encoded Rec.709 luma per material across all
    used texels. The quiet reference is the most frequent ramp step per face.
    Tiny planar details inherit the contrast budget of the complete material.
    """
    assert tiles and (uvs is None) == (atlas is None)
    counters = dict(dark_frames=0, white_rims=0)
    dimensions = {'faces': len(tiles), 'texels': 0}
    if atlas is not None:
        assert set(uvs) == set(tiles)
        H, W = atlas['albedo'].shape[:2]
        owners = np.zeros((H, W), np.uint16)
        det = []
        for key, (x, y, x1, y1) in uvs.items():
            assert 0 <= x < x1 <= W and 0 <= y < y1 <= H, (key, 'UV bounds/handedness')
            assert (x1-x, y1-y) == tiles[key].size
            det.append((x1-x)*(y1-y))
            owners[y:y1,x:x1] += 1
            for channel in CHANNELS:
                assert np.array_equal(atlas[channel][y:y1,x:x1], tiles[key].maps[channel]), (key, channel)
        dimensions.update(atlas=[W,H], min_uv_det=min(det), uv_overlaps=int((owners > 1).sum()))
        assert dimensions['uv_overlaps'] == 0, ('UV overlap', dimensions['uv_overlaps'])
        defects = {k: pixel_defects(v, k) for k,v in atlas.items()}
        assert all(pair == (0,0) for pair in defects.values()), defects
        dimensions.update(atlas_checkers=sum(c for c,_ in defects.values()),
                          atlas_orphans=sum(s for _,s in defects.values()))
    colors = {name: _rgb_key(r.palette) for name, r in RECIPES.items()}
    totals = {}
    by_channel = dict.fromkeys(CHANNELS, 0)
    by_orphans = dict.fromkeys(CHANNELS, 0)
    max_error, lowest_z = 0., 255
    for key, tile in tiles.items():
        m, name = tile.maps, tile.material
        w, h = tile.size
        dimensions['texels'] += w*h
        for channel in CHANNELS:
            shape = (h, w) + {'albedo':(4,), 'normal':(3,), 'emissive':(3,)}.get(channel, ())
            assert m[channel].dtype == np.uint8 and m[channel].shape == shape, (key, channel)
        assert (m['albedo'][:,:,3] == 255).all(), key
        rgb = m['albedo'][:,:,:3]
        codes = _rgb_key(rgb)
        for channel in CHANNELS:
            checks, solo = pixel_defects(m[channel], channel, tile.periodic)
            by_channel[channel] += checks
            by_orphans[channel] += solo
            assert not checks, (key, channel, 'checkerboard', checks)
            assert not solo, (key, channel, 'orphan', solo)
        if name in MATTE_FACES:
            frame, rims = _edge_test(rgb)
            counters['dark_frames'] += frame
            counters['white_rims'] += rims
            assert not (frame or rims), (key, frame, rims)
        height = m['height']
        assert 118 <= height.min() and height.max() <= 136, (key, 'relief')
        assert np.array_equal(normals(height, tile.periodic), m['normal']), (key,'normal derivation')
        lengths = np.linalg.norm(m['normal']/127.5-1, axis=2)
        max_error = max(max_error, float(np.max(abs(lengths-1))))
        lowest_z = min(lowest_z, int(m['normal'][:,:,2].min()))
        assert max_error <= .007 and lowest_z >= 239, (key, 'normal range')
        if name in EMISSIVES:
            assert m['emissive'].any(), (key, 'empty emission')
        else:
            assert not m['emissive'].any(), (key, 'emission leak')
        # An inlay consumes part of the face's quiet-area allowance.
        for material, mask in ((name, ~tile.inlay), ('brass', tile.inlay)):
            if not mask.any():
                continue
            recipe = RECIPES[material]
            stats = totals.setdefault(material, dict(texels=0, faces=0, luma=[255.,0.],
                roughness=[255,0], metallic=[255,0], height=[255,0],
                quiet_pixels=0, body_pixels=0, min_quiet=1.))
            stats['texels'] += int(mask.sum())
            stats['faces'] += 1
            for channel, limits in [('roughness', recipe.roughness), ('metallic', recipe.metallic),
                                    ('height',(118,136))]:
                a = m[channel][mask]
                lo, hi = int(a.min()), int(a.max())
                assert limits[0] <= lo <= hi <= limits[1], (key, material, channel, lo, hi)
                stats[channel] = [min(lo,stats[channel][0]), max(hi,stats[channel][1])]
            lum = rgb[mask] @ [.2126, .7152, .0722]
            stats['luma'] = [min(stats['luma'][0],float(lum.min())), max(stats['luma'][1],float(lum.max()))]
            match = codes[mask,None] == colors[material]
            assert match.any(axis=1).all(), (key, 'off palette')
            if material == name and name not in EMISSIVES:
                values = recipe.steps[match.argmax(axis=1)]
                primary = np.bincount(values).argmax()
                quiet = int((abs(values-primary) <= 1).sum())
                ratio = quiet/(w*h)
                stats['quiet_pixels'] += quiet
                stats['body_pixels'] += w*h
                stats['min_quiet'] = min(stats['min_quiet'], ratio)
                assert ratio >= .5, (key, name, 'quiet', ratio, np.bincount(values))
    for name, stats in totals.items():
        span = (stats['luma'][1]-stats['luma'][0])/2.55
        limit = RECIPES[name].limit
        assert (span >= limit if name in METALS else span <= limit), (name, 'contrast', span)
        stats['delta_L_pct'] = round(span, 3)
        stats['luma'] = [round(n,3) for n in stats['luma']]
        body, quiet = stats.pop('body_pixels'), stats.pop('quiet_pixels')
        if body:
            stats['quiet_pct'] = round(100*quiet/body, 3)
            stats['min_face_quiet_pct'] = round(100*stats['min_quiet'], 3)
            if name in METALS or name == 'tanned_leather':
                assert quiet/body >= (.60 if name == 'tanned_leather' else .55), (name, 'calm plane')
        del stats['min_quiet']
    counters.update(checkers=sum(by_channel.values()), orphans=sum(by_orphans.values()))
    return dict(**dimensions, **counters, materials=totals, channel_checkers=by_channel,
                channel_orphans=by_orphans,
                normal_min_blue=lowest_z,
                normal_max_length_error=round(max_error, 7))
