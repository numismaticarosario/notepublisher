"""Quitar fondo de fotos de billetes: detecta el billete, lo endereza y lo deja sobre fondo blanco."""
import cv2
import numpy as np

DET = 900          # lado mayor de la copia chica donde se busca el billete
OUT_W = 1600       # lado mayor del billete en la foto final (nunca se agranda de más)
MARGIN = 0.04      # margen blanco alrededor
MIN_AREA = 0.08    # el billete tiene que ocupar al menos este % de la foto
ASPECT = (1.15, 3.4)   # proporción largo/alto posible de un billete


def _bg_distance(img, light=0.6):
    """Distancia de cada píxel a los colores del fondo (varios tonos, tomados de los bordes de la foto)."""
    lab = cv2.cvtColor(cv2.bilateralFilter(img, 7, 40, 7), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= light          # el brillo pesa menos: así las sombras confunden menos
    h, w = lab.shape[:2]
    b = max(6, int(min(h, w) * 0.025))
    edge = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                           lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    cv2.setRNGSeed(1)
    k = 4
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
    _, lbl, cen = cv2.kmeans(edge[::max(1, len(edge) // 6000)].copy(), k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(lbl.ravel(), minlength=k) / len(lbl)
    d = np.full((h, w), 1e9, np.float32)
    for c, s in zip(cen, share):
        if s > 0.06:             # un tono que casi no aparece puede ser el propio billete tocando el borde
            d = np.minimum(d, np.linalg.norm(lab - c, axis=2))
    return d


def _masks(img):
    """Varias formas de separar billete y fondo; después se elige la que da el mejor rectángulo."""
    h, w = img.shape[:2]
    d = _bg_distance(img)
    d8 = np.clip(d * 4, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for t in (otsu, otsu * 0.65, otsu * 0.4, 20):
        yield (d8 > t).astype(np.uint8) * 255
    d8 = np.clip(_bg_distance(img, 0.12) * 6, 0, 255).astype(np.uint8)      # solo color: ignora la sombra
    otsu, _ = cv2.threshold(d8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for t in (otsu, otsu * 0.6):
        yield (d8 > t).astype(np.uint8) * 255
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.morphologyEx(cv2.GaussianBlur(gray, (3, 3), 0), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    for t in (12, 22, 40):       # por textura: el billete tiene dibujo, el fondo liso no
        yield (g > t).astype(np.uint8) * 255
    # GrabCut: separa mejor sobre madera, tela o fondos con dibujo
    s = 420 / max(h, w)
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    m = np.full((sh, sw), cv2.GC_PR_FGD, np.uint8)
    b = max(4, int(min(sh, sw) * 0.03))
    m[:b] = m[-b:] = cv2.GC_BGD
    m[:, :b] = m[:, -b:] = cv2.GC_BGD
    try:
        cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
        fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8) * 255
        yield cv2.resize(fg, (w, h), interpolation=cv2.INTER_NEAREST)
    except cv2.error:
        pass


def _order(q):
    """Esquinas en orden: arriba-izq, arriba-der, abajo-der, abajo-izq."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]     # sentido horario en la imagen
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def _cross(l1, l2):
    (vx, vy, x, y), (ux, uy, p, q) = l1, l2
    det = vx * -uy + ux * vy
    if abs(det) < 1e-6:
        return None
    t = ((p - x) * -uy + ux * (q - y)) / det
    return np.array([x + t * vx, y + t * vy], np.float32)


def _fit_quad(contour):
    """Ajusta una recta a cada lado del billete y cruza las rectas para obtener las 4 esquinas."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    box = _order(cv2.boxPoints(cv2.minAreaRect(pts)))
    quad = box
    for _ in range(3):
        lines = []
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            L = np.linalg.norm(b - a)
            if L < 10:
                return box
            u = (b - a) / L
            rel = pts - a
            along, off = rel @ u, np.abs(rel @ np.array([-u[1], u[0]]))
            near = pts[(along > 0.08 * L) & (along < 0.92 * L) & (off < 0.05 * L)]
            if len(near) < 15:
                lines.append((u[0], u[1], a[0], a[1]))
            else:
                lines.append(cv2.fitLine(near, cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel())
        new = [_cross(lines[i - 1], lines[i]) for i in range(4)]
        if any(n is None for n in new):
            return box
        quad = np.array(new, np.float32)
    # si el ajuste se fue lejos del rectángulo inicial, no es confiable
    diag = np.linalg.norm(box[0] - box[2])
    return quad if np.abs(quad - box).max() < 0.12 * diag else box


def _sides(q):
    return [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]


def _score(mask):
    """Posibles billetes de una máscara: lista de (puntaje, esquinas)."""
    h, w = mask.shape
    found = []
    for k in (5, 13, 25):
        m = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
        for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(c)
            if area < MIN_AREA * h * w:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            if (x <= 1) + (y <= 1) + (x + bw >= w - 1) + (y + bh >= h - 1) >= 2:
                continue                                    # es el fondo, o la foto ya viene recortada
            q = _fit_quad(c)
            if not cv2.isContourConvex(q.reshape(-1, 1, 2)):
                continue
            s = _sides(q)
            a, b = (s[0] + s[2]) / 2, (s[1] + s[3]) / 2
            ratio = max(a, b) / max(min(a, b), 1)
            if not ASPECT[0] <= ratio <= ASPECT[1]:
                continue
            qm = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(qm, np.round(q).astype(np.int32), 1)
            cm = np.zeros((h, w), np.uint8)
            cv2.drawContours(cm, [c], -1, 1, -1)
            iou = (qm & cm).sum() / max((qm | cm).sum(), 1)     # qué tan rectangular es
            par = min(s[0], s[2]) / max(s[0], s[2]) * min(s[1], s[3]) / max(s[1], s[3])
            found.append((iou ** 3 * par, q))
    return found


def _steps(rows):
    """rows: (desplazamiento, muestras, 3). Para cada desplazamiento mide si hay un corte nítido y parejo a lo
    largo de todo el lado. Una sombra cambia de a poco, así que no cuenta. Devuelve (fuerza, parejo)."""
    n, m, _ = rows.shape
    q = m // 24
    blk = rows[:, :q * 24].reshape(n, 24, q, 3).mean(2)               # 24 tramos a lo largo del lado
    k = 4
    cs = np.concatenate([np.zeros((1, 24, 3), np.float32), np.cumsum(blk, 0)])
    diff = np.zeros((n, 24, 3), np.float32)
    for o in range(k + 1, n - k - 1):
        diff[o] = (cs[o + 1 + k] - cs[o + 1]) / k - (cs[o] - cs[o - k]) / k
    med = np.median(diff, axis=1)
    mag = np.linalg.norm(med, axis=1)
    unit = med / np.maximum(mag, 1e-6)[:, None]
    agree = ((diff * unit[:, None]).sum(2) > 0.4 * mag[:, None]).mean(1)
    return mag, agree


def _rough(strip):
    """Cuánto dibujo tiene una franja, sin contar los cambios lentos de luz a lo largo del lado."""
    q = strip.shape[1] // 24
    b = strip[:, :q * 24].reshape(len(strip), 24, q, 3)
    return float(np.median(b.std(axis=2).max(2)))


def _rectify(img, q):
    """Endereza el billete con un marco extra alrededor, para mirar qué hay a cada lado de los bordes."""
    H = 520
    s = _sides(q)
    W = int(round(H * max(s[0], s[2]) / max(s[1], s[3])))
    ext = int(0.2 * min(H, W))
    dst = np.array([[ext, ext], [ext + W, ext], [ext + W, ext + H], [ext, ext + H]], np.float32)
    M = cv2.getPerspectiveTransform(np.asarray(q, np.float32), dst)
    size = (W + 2 * ext, H + 2 * ext)
    R = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, size)
    lab = cv2.cvtColor(cv2.GaussianBlur(R, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    depth = int(0.1 * min(H, W))
    sides = []
    for side in range(4):                                             # arriba, derecha, abajo, izquierda
        a, v = np.rot90(lab, side), np.rot90(valid, side)             # deja el lado buscado arriba
        m = int(0.08 * (a.shape[1] - 2 * ext))
        rows = a[:ext + depth, ext + m:a.shape[1] - ext - m][::-1]    # índice 0 = bien adentro; crece hacia afuera
        good = (v[:ext + depth, ext + m:a.shape[1] - ext - m][::-1] > 250).mean(1) > 0.98
        sides.append((rows, good, *_steps(rows)))
    return W, H, ext, M, depth, sides


def _sharpness(img, q):
    """Qué tan nítido es el lado más flojo del rectángulo (un borde de sombra no es nítido)."""
    *_, base, sides = _rectify(img, q)
    return min(float((mag[base - 4:base + 5] * agree[base - 4:base + 5]).max()) for _, _, mag, agree in sides)


def _fix_sides(img, q, locked):
    """Corrige cada lado: agranda si quedó afuera el margen blanco del billete, achica si entró sombra."""
    W, H, ext, M, base, sides = _rectify(img, q)
    moved = []
    for n, (rows, good, mag, agree) in enumerate(sides):
        sharp = (mag > 4.0) & (agree > 0.75) & good
        off = 0
        out = [o for o in range(len(rows) - 6, base + 6, -1) if sharp[o] and mag[o] >= mag[o - 3:o + 4].max()]
        top = max((mag[o] for o in out), default=0)
        # 1) hacia afuera: solo si lo que hay entre medio es papel (claro y liso)
        for o in out:
            if mag[o] >= 0.35 * top:
                strip = rows[base + 4:o - 2]
                if len(strip) < 3:
                    break
                L = strip[..., 0]
                flat = _rough(strip)
                chroma = np.linalg.norm(np.median(strip, axis=(0, 1))[1:] - 128)
                if np.median(L) > 165 and flat < 9 and chroma < 22 and good[base:o].all():
                    off = o - base
                    break
        # 2) hacia adentro: el lado actual no tiene corte nítido (es el final de una sombra)
        if off == 0 and n not in locked:
            here = mag[base - 4:base + 5].max()
            inner = [o for o in range(base - 5, 6, -1) if sharp[o] and mag[o] >= mag[o - 3:o + 4].max()]
            if inner and here < 0.45 * mag[inner[0]] and base - inner[0] < 0.07 * min(H, W):
                strip = rows[inner[0] + 3:base - 1]
                darker = np.median(strip[..., 0]) < np.median(rows[base + 12:base + 30, :, 0]) - 4 if len(strip) else False
                if darker and _rough(strip) < 10:      # sombra lisa, sin dibujo
                    off = inner[0] - base
        if off > 0:
            locked.add(n)
        moved.append(off)
    t, r, b, l = moved
    new = np.array([[ext - l, ext - t], [ext + W + r, ext - t], [ext + W + r, ext + H + b], [ext - l, ext + H + b]], np.float32)
    return cv2.perspectiveTransform(new[None], np.linalg.inv(M))[0], any(moved)


def _refine(img, q):
    """Ajusta cada borde en la foto grande: busca el corte nítido más externo y le pasa una recta."""
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    c = q.mean(0)
    reach = 0.012 * max(_sides(q))
    t = np.linspace(-reach, reach, 61)                          # de adentro hacia afuera
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        u = (b - a) / np.linalg.norm(b - a)
        n = np.array([u[1], -u[0]], np.float32)
        if n @ ((a + b) / 2 - c) < 0:
            n = -n
        P = a + np.linspace(0.04, 0.96, 240)[:, None] * (b - a)
        X = (P[:, None, 0] + t * n[0]).astype(np.float32)
        Y = (P[:, None, 1] + t * n[1]).astype(np.float32)
        prof = cv2.blur(cv2.remap(lab, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), (1, 9))
        k = 5
        cs = np.concatenate([np.zeros((len(P), 1, 3), np.float32), np.cumsum(prof, 1)], axis=1)
        idx = np.arange(k, len(t) - k)
        step = np.linalg.norm((cs[:, idx + k + 1] - cs[:, idx + 1]) / k - (cs[:, idx] - cs[:, idx - k]) / k, axis=2)
        pts = []
        for r in range(len(P)):
            m = step[r].max()
            if m < 4:
                continue
            pk = [j for j in range(1, step.shape[1] - 1) if step[r, j] >= max(0.5 * m, step[r, j - 1], step[r, j + 1])]
            if pk:
                x = P[r] + n * t[idx[pk[-1]]]
                if 1 < x[0] < w - 2 and 1 < x[1] < h - 2:
                    pts.append(x)
        if len(pts) >= 80:
            f = cv2.fitLine(np.array(pts, np.float32), cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
            lines.append(f if abs(f[0] * u[1] - f[1] * u[0]) < 0.02 else (u[0], u[1], a[0], a[1]))
        else:
            lines.append((u[0], u[1], a[0], a[1]))
    new = [_cross(lines[i - 1], lines[i]) for i in range(4)]
    if any(x is None for x in new):
        return q
    new = np.array(new, np.float32)
    return new if np.linalg.norm(new - q, axis=1).max() < 2.5 * reach else q


def _clean_edges(note, bg):
    """Blanquea los restos de fondo pegados al borde (puntas gastadas, dobleces), sin entrar al billete."""
    h, w = note.shape[:2]
    lab = cv2.cvtColor(note, cv2.COLOR_BGR2LAB).astype(np.float32)
    band = max(4, int(0.03 * min(h, w)))
    core = np.median(lab[band:3 * band].reshape(-1, 3), axis=0)
    if np.linalg.norm(core - bg) < 25:                  # fondo y billete parecidos: mejor no tocar
        return note
    like = (np.linalg.norm(lab - bg, axis=2) < 16).astype(np.uint8)
    like[band:h - band, band:w - band] = 0
    pad = cv2.copyMakeBorder(like, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=1)
    _, lbl = cv2.connectedComponents(pad, connectivity=4)
    out = (lbl == lbl[0, 0])[1:-1, 1:-1].astype(np.uint8) * 255
    out = cv2.dilate(out, np.ones((3, 3), np.uint8)) if out.any() else out
    alpha = cv2.GaussianBlur(out, (3, 3), 0).astype(np.float32)[..., None] / 255
    return (note * (1 - alpha) + 255 * alpha).astype(np.uint8)


def remove_background(data: bytes):
    """Recibe los bytes de una foto y devuelve (jpeg_bytes, ok). Si no detecta el billete, ok=False."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)     # respeta la rotación del celular
    if img is None:
        return None, False
    s = min(1.0, 2800 / max(img.shape[:2]))
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    e = min(1.0, DET / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=e, fy=e, interpolation=cv2.INTER_AREA) if e < 1 else img

    found = []
    for m in _masks(small):
        found += _score(m)
    top = max((f[0] for f in found), default=0)
    if top < 0.62:
        return None, False
    short = []                                  # los mejores, sin repetidos
    for sc, q in sorted(found, key=lambda f: -f[0]):
        if sc < 0.8 * top or len(short) == 8:
            break
        if all(np.abs(_order(q) - o).max() > 4 for _, o in short):
            short.append((sc, _order(q)))
    q = max(short, key=lambda f: f[0] * (0.25 + 0.75 * min(1.0, _sharpness(small, f[1]) / 25)))[1] / e
    locked = set()
    for _ in range(2):
        q, changed = _fix_sides(img, q, locked)
        if not changed:
            break
    # foto que ya viene recortada al ras: lo que rodea al dibujo es el margen del propio billete
    sh, sw = small.shape[:2]
    f = q * e
    if np.ptp(f[:, 0]) > 0.8 * sw and np.ptp(f[:, 1]) > 0.8 * sh:
        rest = np.ones((sh, sw), np.uint8)
        cv2.fillConvexPoly(rest, np.round(f).astype(np.int32), 0)
        rest = cv2.erode(rest, np.ones((3, 3), np.uint8)) > 0
        px = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)[rest].astype(np.float32)
        if len(px) and np.median(px[:, 0]) > 165 and np.linalg.norm(np.median(px, 0)[1:] - 128) < 22:
            hh, ww = img.shape[:2]
            q = np.array([[0, 0], [ww - 1, 0], [ww - 1, hh - 1], [0, hh - 1]], np.float32)
    q = _order(_refine(img, q))
    a, b, c, d = _sides(q)
    W, H = max(a, c), max(b, d)
    k = min(1.0, OUT_W / max(W, H))
    W, H = int(round(W * k)), int(round(H * k))
    dst = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    flags = cv2.INTER_AREA if k < 0.6 else cv2.INTER_CUBIC
    note = cv2.warpPerspective(img, M, (W, H), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))

    # color del fondo justo al lado del billete
    g = max(6, int(0.02 * max(W, H)))
    T = np.array([[1, 0, g], [0, 1, g], [0, 0, 1]], np.float64)
    wide = cv2.warpPerspective(img, T @ M, (W + 2 * g, H + 2 * g), borderMode=cv2.BORDER_REPLICATE)
    ring = np.concatenate([wide[:g // 2].reshape(-1, 3), wide[-(g // 2):].reshape(-1, 3),
                           wide[:, :g // 2].reshape(-1, 3), wide[:, -(g // 2):].reshape(-1, 3)])
    bg = np.median(cv2.cvtColor(ring[None], cv2.COLOR_BGR2LAB)[0].astype(np.float32), axis=0)
    note = _clean_edges(note, bg)

    p = int(round(MARGIN * max(W, H)))
    out = cv2.copyMakeBorder(note, p, p, p, p, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 93])
    return (buf.tobytes(), True) if ok else (None, False)
