"""Report -> Telegram text and pictures."""
import io
from html import escape

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cv.model import NAMES
from cv.predict import P_COLS
from price.similar import SHOWN

DISTRICTS = {"Мирзо-Улугбекский район": "Mirzo-Ulugbek", "Яшнабадский район": "Yashnabad", "Юнусабадский район": "Yunusabad",
             "Яккасарайский район": "Yakkasaray", "Мирабадский район": "Mirabad", "Сергелийский район": "Sergeli",
             "Чиланзарский район": "Chilanzar", "Шайхантахурский район": "Shaykhantakhur", "Алмазарский район": "Almazar",
             "Учтепинский район": "Uchtepa", "Бектемирский район": "Bektemir"}
MARKETS = {"new": "new building", "secondary": "secondary market"}
COLORS = {0: (120, 120, 120), 1: (214, 120, 30), 2: (190, 50, 50), 3: (30, 140, 80)}
SQUARE = 300


def font(size):
    for name in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def jpeg(im):
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    out.seek(0)
    return out


def photo_card(report):
    """All photos of the listing, each with its class."""
    n = len(report.photos)
    cols = min(3 if n <= 9 else 4, n)
    rows = (n + cols - 1) // cols
    gap, strip = 8, 40
    im = Image.new("RGB", (cols * (SQUARE + gap) + gap, rows * (SQUARE + strip + gap) + gap), (245, 245, 245))
    dr, f = ImageDraw.Draw(im), font(20)
    probs = report.table[P_COLS].values
    for i, photo in enumerate(report.photos):
        c = int(probs[i].argmax())
        x, y = gap + i % cols * (SQUARE + gap), gap + i // cols * (SQUARE + strip + gap)
        p = photo.resize((SQUARE, SQUARE))
        if c == 0:                                  # ignored photos are faded
            p = Image.blend(p, Image.new("RGB", p.size, (245, 245, 245)), 0.55)
        im.paste(p, (x, y))
        dr.rectangle([x, y + SQUARE, x + SQUARE, y + SQUARE + strip], fill=COLORS[c])
        dr.text((x + 10, y + SQUARE + 8), f"{NAMES[c]}  {probs[i, c]:.0%}", fill="white", font=f)
    return jpeg(im)


def heat_card(photo, cam, cls, prob, number=None):
    """Photo and the same photo with the places that decided the class. number: photo number in the listing."""
    size = 480
    a = photo.resize((size, size))
    h = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)) / 255.0
    colour = np.stack([np.clip(2 * h, 0, 1), np.clip(2 - 2 * h, 0, 1) * (h > 0.15), np.zeros_like(h)], 2) * 255
    alpha = (h * 0.6)[:, :, None]
    b = Image.fromarray((np.asarray(a) * (1 - alpha) + colour * alpha).astype(np.uint8))
    im = Image.new("RGB", (size * 2 + 8, size + 44), COLORS[cls])
    im.paste(a, (0, 0)), im.paste(b, (size + 8, 0))
    head = f"Photo {number} · " if number else ""
    ImageDraw.Draw(im).text((12, size + 8), f"{head}{NAMES[cls]}  {prob:.0%}: what the network looked at", fill="white", font=font(22))
    return jpeg(im)


def money(x):
    return f"${round(x, -2):,.0f}"


def flat_line(x):
    return f"{x.rooms:.0f} room{'s' if x.rooms > 1 else ''}, {x.area_m2:g} m², floor {x.floor:.0f}/{x.floors_total:.0f}"


def condition_text(s):
    if s["cond"] == 0:
        return "cannot tell: no photos of the apartment itself"
    if s["confidence"] < 0.6:
        parts = [f"{NAMES[c].lower()} {s[f'share{c}']:.0%}" for c in (1, 2, 3) if s[f"share{c}"] > 0.15]
        return "<b>mixed</b> (" + ", ".join(parts) + ")"
    return f"<b>{NAMES[s['cond']]}</b> ({s['confidence']:.0%})"


def verdict(r):
    g = r.gap
    if r.price > r.high * r.row.area_m2:
        return f"🔴 <b>{g:.0%} above the fair price</b>"
    if r.price < r.low * r.row.area_m2:
        return f"🔵 <b>{-g:.0%} below the fair price</b>. Check why: documents, real state, location"
    return f"🟢 <b>Normal price</b> ({g:+.0%} to our estimate)"


def report_text(r):
    x, s, area = r.row, r.condition, r.row.area_m2
    t = ["🏠 <b>FlatLens</b>",
         f"{flat_line(x)}, {DISTRICTS.get(x.district, x.district)}, {MARKETS[x.market]}",
         f"Asking price: <b>{money(r.price)}</b> (${x.price_m2:,.0f}/m²)"
         + (f", {x.price_sum / 1e6:,.0f} mln sum" if "price_sum" in x else ""), ""]
    bad = s["n_photos"] - s["n_interior"]
    t.append(f"📸 Photos: {s['n_photos']} → {s['n_interior']} of the apartment"
             + (f", {bad} ignored (facade, plan, render, ad)" if bad else ""))
    t.append(f"🛠 Condition by photos: {condition_text(s)}")
    if r.claim:
        mark = {True: " ✅ matches the photos", False: " ⚠️ <b>does not match the photos</b>", None: ""}[r.claim_matches]
        t.append(f"📝 Seller says: {r.claim}{mark}")
        if r.claim_matches is False and s["cond"] == 3 and x.renovation_text in ("Черновая отделка", "Предчистовая отделка"):
            t.append("      The photos may show a show flat, not this apartment.")
    for n, k in r.stock[:1]:
        t.append(f"🖼 Photo {n + 1} is also in {k} other listings (developer's picture)")
    if len(r.copies):
        prices = r.copies.price_usd
        t.append(f"♻️ The same apartment is in {len(r.copies)} more listing{'s' * (len(r.copies) > 1)}: {money(prices.min())}"
                 + (f" – {money(prices.max())}" if prices.max() > prices.min() else ""))
    if r.reused:
        t.append(f"🖼 {r.reused} listing{'s' * (r.reused > 1)} of other apartments use{'' if r.reused > 1 else 's'} the same photos")
    t += ["", f"💰 Fair price: <b>{money(r.low * area)} – {money(r.high * area)}</b>, about {money(r.fair * area)}"]
    if len(r.similar):
        t.append(f"from {len(r.similar)} similar apartments, corrected for the differences")
    t.append(verdict(r))
    if r.renovated is not None:
        ren = r.renovated * area
        diff = ren - r.fair * area
        if diff > max(3000, 0.05 * r.price):
            t.append(f"🔧 The same, but freshly renovated: about {money(ren)}. "
                     f"If the renovation costs more than {money(diff)}, a renovated one is the better deal")
    if len(r.similar):
        same = f", {NAMES[s['cond']].lower()} by photos, the closest look first" if s["cond"] else ""
        t += ["", f"🏘 <b>Similar apartments</b> ({DISTRICTS.get(x.district, x.district)}{same}), "
                  f"median of {SHOWN}: ${r.similar.price_m2[:SHOWN].median():,.0f}/m²:"]
        for _, c in r.similar.head(5).iterrows():
            t.append(f'• <a href="{escape(c.url)}">{money(c.price_usd)}</a>: {flat_line(c)}, ${c.price_m2:,.0f}/m²')
    else:
        t += ["", "🏘 Too few similar apartments to show."]
    t += ["", "ℹ️ These are asking prices. The final deal is usually lower."]
    return "\n".join(t)
