#!/usr/bin/env python3
"""
Rebuild the Post-CT AKI (KDIGO) scenario figure in the Scale 2.0 brand style.
Single layout model -> emits BOTH:
  - aug4_AKI_scale.excalidraw  (native, editable; Scale palette; clean 'architect' strokes)
  - aug4_AKI_scale.svg         (Host Grotesk + Geist Mono embedded; source for the PNG)

Content fixes applied vs the original figure:
  * "creatinine timeline (CT -7 d ...)"  -> "creatinine timeline (pre-admission baseline -> CT +48 h)"
  * "establish interpretable pre-CT baseline" -> "... pre-admission baseline (3-12 mo -> admission -> MDRD if CKD)"
  * Panel B / Panel C left axis anchor "-7 d" -> "baseline"  (broken axis in Panel B)
  * Medically Ambiguous card broadened: dialysis/ESRD OR labile baseline
"""
import base64, json, os, html, math

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts")  # bundled copy

# ---- Scale 2.0 palette ------------------------------------------------------
EVERGREEN = "#193A29"
ATLAS     = "#273252"
TAN       = "#A8927C"
PURPLE    = "#79648C"
SLATE     = "#839CB2"
GRAY_SOFT = "#929292"
GRAY_MED  = "#C7C7C7"
GRAY_WHIS = "#EAEAEA"
INK       = "#1B2420"       # near-black evergreen ink
INK_SUB   = "#5B6660"
WHITE     = "#ffffff"
RED       = "#B4472F"       # muted terracotta for KDIGO threshold line

# very light card background tints (blended ~85-90% toward white)
TINT_NEUTRAL = "#F4F6F5"
BORDER_NEUTRAL = "#E1E7E3"
TINT_GREEN  = "#E9EDEB"
TINT_SLATE  = "#EEF2F5"
TINT_TAN    = "#F3EFEB"
TINT_PURPLE = "#ECE9EF"

W, H = 1120, 802

prims = []  # neutral primitives -> serialized to both SVG and excalidraw

def rect(x, y, w, h, fill=None, stroke=None, sw=1.0, r=0, dashed=False, opacity=100):
    prims.append(dict(t="rect", x=x, y=y, w=w, h=h, fill=fill, stroke=stroke,
                      sw=sw, r=r, dashed=dashed, opacity=opacity))

def dot(cx, cy, rad, fill, stroke=None):
    prims.append(dict(t="ellipse", x=cx-rad, y=cy-rad, w=2*rad, h=2*rad,
                      fill=fill, stroke=stroke or fill, sw=1.0, opacity=100))

def ring(cx, cy, rad, stroke, sw=1.6):          # stroke-only circle (icons)
    prims.append(dict(t="ellipse", x=cx-rad, y=cy-rad, w=2*rad, h=2*rad,
                      fill=None, stroke=stroke, sw=sw, opacity=100))

def line(pts, stroke, sw=1.5, dashed=False, opacity=100):
    prims.append(dict(t="line", pts=pts, stroke=stroke, sw=sw, dashed=dashed, opacity=opacity))

def band(x, y, w, h, fill, opacity=22):
    prims.append(dict(t="rect", x=x, y=y, w=w, h=h, fill=fill, stroke=None,
                      sw=0, r=0, dashed=False, opacity=opacity))

def T(x, y, s, size, color=INK, font="sans", weight="normal", anchor="start", angle=0):
    prims.append(dict(t="text", x=x, y=y, s=s, size=size, color=color,
                      font=font, weight=weight, anchor=anchor, angle=angle))

def cw(s, size):  # crude text-width estimate
    return len(s) * size * 0.52

# =============================================================================
# PANEL A  — Scenario specification
# =============================================================================
T(36, 34, "A)  Scenario specification", 20, EVERGREEN, weight="bold")
T(372, 37, "Post-CT acute kidney injury (KDIGO)", 16, INK, weight="bold")

cardA_y, cardA_h = 66, 184
cw3 = 330
xs = [36, 397, 758]
for x in xs:
    rect(x, cardA_y, cw3, cardA_h, fill=TINT_NEUTRAL, stroke=BORDER_NEUTRAL, sw=1.2, r=14)

def icon(kind, ox, oy, color):  # minimal line-icon in a ~20px box (both serializers)
    if kind == "query":                       # magnifying glass
        ring(ox+8, oy+8, 6, color, sw=1.7)
        line([(ox+12.4, oy+12.4), (ox+18, oy+18)], color, sw=2.0)
    elif kind == "ops":                        # clipboard checklist
        rect(ox+3, oy+2, 15, 17, fill=None, stroke=color, sw=1.5, r=2)
        rect(ox+8, oy-0.5, 5, 3.2, fill=color, stroke=None, sw=0, r=1)          # clip tab
        line([(ox+6, oy+7.6), (ox+7.7, oy+9.2), (ox+10.2, oy+5.6)], color, sw=1.5)  # check
        line([(ox+11.4, oy+7.4), (ox+15, oy+7.4)], color, sw=1.3)
        line([(ox+6, oy+12), (ox+15, oy+12)], color, sw=1.3)
        line([(ox+6, oy+15.4), (ox+15, oy+15.4)], color, sw=1.3)
    elif kind == "evidence":                   # stacked records / citations
        rect(ox+7, oy+2, 10, 13, fill=None, stroke=color, sw=1.4, r=2)          # back page
        rect(ox+3, oy+5, 11, 14, fill=TINT_NEUTRAL, stroke=color, sw=1.5, r=2)  # front page (opaque)
        line([(ox+6, oy+10), (ox+11, oy+10)], color, sw=1.3)
        line([(ox+6, oy+13), (ox+11, oy+13)], color, sw=1.3)
        line([(ox+6, oy+16), (ox+11, oy+16)], color, sw=1.3)
    elif kind == "flask":                      # Labs — Erlenmeyer flask
        line([(ox+6,oy+2),(ox+6,oy+7),(ox+2.5,oy+16),(ox+13.5,oy+16),(ox+10,oy+7),(ox+10,oy+2)], color, sw=1.5)
        line([(ox+4.5,oy+2),(ox+11.5,oy+2)], color, sw=1.7)            # mouth
        line([(ox+4.6,oy+12.5),(ox+11.4,oy+12.5)], color, sw=1.3)     # liquid level
    elif kind == "scan":                       # Radiology — image/photo glyph
        rect(ox+1.5, oy+2, 16, 14, fill=None, stroke=color, sw=1.6, r=3)         # frame
        ring(ox+6, oy+7, 1.9, color, sw=1.4)                                     # sun
        line([(ox+3, oy+15), (ox+7, oy+10.5), (ox+9.5, oy+13),
              (ox+12.5, oy+8.5), (ox+16, oy+15)], color, sw=1.5)                 # mountains
    elif kind == "list":                       # Orders / context — bulleted list
        for yy in (oy+4, oy+9, oy+14):
            dot(ox+3.2, yy, 1.4, color)
            line([(ox+6.6, yy), (ox+15.5, yy)], color, sw=1.4)
    elif kind == "kidney":                     # Dialysis / ESRD — kidney (smooth bean)
        cx, cy, R, N = ox+9, oy+9, 7.6, 48
        pts = []
        for i in range(N+1):
            th = 2*math.pi*i/N
            dent = 0.46*math.exp(-((th-math.pi)/0.72)**2)   # concave hilum on the left
            rr = R*(1-dent)
            pts.append((cx + rr*math.cos(th), cy + rr*1.05*math.sin(th)))
        line(pts, color, sw=1.5)

# Card 1 — Clinical query
icon("query", xs[0]+16, cardA_y+13, EVERGREEN)
T(xs[0]+46, cardA_y+30, "Clinical query", 14, EVERGREEN, weight="bold")
q = ["Did the patient develop AKI within",
     "48 h after CT? Apply published",
     "criteria; assess AKI following CT,",
     "not contrast-caused injury."]
for i, ln in enumerate(q):
    T(xs[0]+20, cardA_y+62 + i*22, ln, 12.5, INK)

# Card 2 — Operational evaluation criteria
icon("ops", xs[1]+16, cardA_y+13, ATLAS)
T(xs[1]+46, cardA_y+30, "Operational evaluation criteria", 13.5, ATLAS, weight="bold")
ops = [("establish CT time", None),
       ("establish interpretable pre-admission", "baseline (3–12 mo → admission → MDRD if CKD)"),
       ("retrieve post-CT creatinine within 48 h", None),
       ("apply KDIGO thresholds", None),
       ("determine exclusions and indeterminacy", None)]
yb = cardA_y+58
for main, cont in ops:
    dot(xs[1]+24, yb-4, 2.6, ATLAS)
    T(xs[1]+34, yb, main, 11.5, INK)
    yb += 17
    if cont:
        T(xs[1]+34, yb, cont, 11.5, INK_SUB)
        yb += 17

# Card 3 — Evidence and grounding requirements
icon("evidence", xs[2]+16, cardA_y+13, "#7A6144")
T(xs[2]+46, cardA_y+30, "Evidence and grounding requirements", 12.5, "#7A6144", weight="bold")
ev = [("creatinine timeline", "(pre-admission baseline → CT +48 h)"),
      ("radiology record for CT timing", None),
      ("dialysis / ESRD status", None),
      ("citations to supporting records", None)]
yb = cardA_y+62
for main, cont in ev:
    dot(xs[2]+24, yb-4, 2.6, TAN)
    T(xs[2]+34, yb, main, 11.5, INK)
    yb += 17
    if cont:
        T(xs[2]+34, yb, cont, 11.5, INK_SUB)
        yb += 17

# panel divider
line([(36, 268), (W-40, 268)], GRAY_WHIS, sw=1.0)

# =============================================================================
# PANEL B  — Patient-specific case instantiation
# =============================================================================
T(36, 292, "B)  Patient-specific case instantiation", 20, EVERGREEN, weight="bold")

pill = "subject_id: XXXXX      hadm_id: XXXXX      index CT: YYYY-MM-DD HH:MM"
pw = cw(pill, 13) + 44
rect(W/2 - pw/2, 314, pw, 30, fill=GRAY_WHIS, stroke=GRAY_MED, sw=1.0, r=8)
T(W/2, 334, pill, 13, INK_SUB, font="mono", anchor="middle")

T(36, 384, "Retrieved evidence slice", 12.5, INK_SUB, weight="bold")

# broken timeline axis
ax_y = 384
xL0, xL1 = 250, 322            # baseline (pre-admission) segment
xbrk = 342                     # break gap
xM0, xR = 372, W-44            # admission/CT -> +48h segment
xCT = 690
line([(xL0, ax_y), (xL1, ax_y)], SLATE, sw=2.4)
line([(xM0, ax_y), (xR, ax_y)], SLATE, sw=2.4)
# axis break marks (//)
for dx in (0, 8):
    line([(xL1+dx+2, ax_y-6), (xL1+dx-2, ax_y+6)], GRAY_SOFT, sw=1.6)
# baseline dots (pre-admission) on left segment
for cx in (270, 300):
    dot(cx, ax_y, 5, ATLAS)
# pre-CT (admission window) blue dots
for cx in (420, 500, 590):
    dot(cx, ax_y, 5, ATLAS)
# CT marker
line([(xCT, ax_y-11), (xCT, ax_y+11)], GRAY_SOFT, sw=2.2)
# post-CT green dots
for cx in (760, 850, 950, 1040):
    dot(cx, ax_y, 5, EVERGREEN)

T(286, ax_y+24, "baseline", 10.5, INK_SUB, anchor="middle")
T(286, ax_y+38, "(3–12 mo pre-adm)", 9.5, INK_SUB, anchor="middle")
T(xCT, ax_y+26, "CT", 11, INK, weight="bold", anchor="middle")
T(xR, ax_y+24, "+48 h", 10.5, INK_SUB, anchor="middle")

# category chips (icon + label, centered as a pair)
cats = [("Labs","flask"), ("Radiology","scan"),
        ("Orders / context","list"), ("Dialysis / ESRD","kidney")]
ccw, cgap, islot = 232, 18, 20
cx0 = (W - (4*ccw + 3*cgap)) / 2
for i, (c, ik) in enumerate(cats):
    x = cx0 + i*(ccw+cgap)
    rect(x, 438, ccw, 30, fill=TINT_SLATE, stroke="#DCE4EA", sw=1.0, r=8)
    tw = cw(c, 12)
    sx = x + (ccw - (islot + 6 + tw)) / 2
    icon(ik, sx, 444, ATLAS)
    T(sx + islot + 6, 458, c, 12, ATLAS, anchor="start", weight="bold")

line([(36, 500), (W-40, 500)], GRAY_WHIS, sw=1.0)

# =============================================================================
# PANEL C  — Reference adjudication across patient cases
# =============================================================================
T(36, 524, "C)  Reference adjudication across patient cases", 20, EVERGREEN, weight="bold")

# legend — own row beneath the header
leg_y = 552
dot(42, leg_y-4, 5, ATLAS);      T(54, leg_y, "Blue = pre-CT creatinine", 11, INK_SUB)
dot(300, leg_y-4, 5, EVERGREEN);  T(312, leg_y, "Green = post-CT creatinine", 11, INK_SUB)
line([(596, leg_y-4), (618, leg_y-4)], RED, sw=2.2, dashed=True)
T(626, leg_y, "Dashed red = KDIGO threshold", 11, INK_SUB)

# four adjudication cards
cardC_y, cardC_h = 572, 208
cw4 = 250
gap4 = (1040 - 4*cw4) / 3
xs4 = [36 + i*(cw4+gap4) for i in range(4)]

cards = [
    dict(sym="✓", title="Yes", sub="KDIGO threshold met",
         color=EVERGREEN, tint=TINT_GREEN,
         cap=["Post-CT creatinine crosses the", "case-specific threshold."]),
    dict(sym="—", title="No", sub="KDIGO threshold not met",
         color="#4E5B6B", tint=TINT_SLATE,
         cap=["Adequate post-CT sampling,", "but values remain below threshold."]),
    dict(sym="?", title="Indeterminate: Lack of Data", sub="Timing or post-CT evidence insufficient",
         color="#7A6144", tint=TINT_TAN,
         cap=["Required temporal window cannot", "be established reliably."]),
    dict(sym="⚖", title="Indeterminate: Medically Ambiguous",
         sub="Chronic dialysis/ESRD or labile baseline",
         color=PURPLE, tint=TINT_PURPLE,
         cap=["Measurements available, but no stable", "baseline — KDIGO N/A under dialysis/ESRD."]),
]

def miniplot(x, y, w, h, kind):
    """draw a creatinine-vs-time mini chart in box (x,y,w,h)."""
    px0, px1 = x+26, x+w-12
    py0, py1 = y+6, y+h-6          # py0 top, py1 bottom (x-axis)
    thr = py0 + (py1-py0)*0.34     # threshold line height
    ctx = px0 + (px1-px0)*0.42     # CT vertical line x
    # axes
    line([(px0, py0), (px0, py1)], GRAY_MED, sw=1.2)
    line([(px0, py1), (px1, py1)], GRAY_MED, sw=1.2)
    # CT vertical
    line([(ctx, py0), (ctx, py1)], GRAY_SOFT, sw=1.4)
    # threshold dashed red
    line([(px0, thr), (px1, thr)], RED, sw=1.8, dashed=True)
    # y label (rotated)
    T(x+13, (py0+py1)/2, "Creatinine", 9, INK_SUB, anchor="middle", angle=-90)
    # x ticks
    T(px0, py1+14, "baseline", 8.5, INK_SUB, anchor="middle")
    T(ctx, py1+14, "CT", 8.5, INK_SUB, anchor="middle")
    T(px1, py1+14, "+48 h", 8.5, INK_SUB, anchor="middle")

    def PX(fx): return px0 + (px1-px0)*fx
    def PY(fy): return py1 - (py1-py0)*fy   # fy 0..1 bottom..top

    if kind == "yes":
        pre = [(0.06,0.30),(0.20,0.33),(0.34,0.36)]
        post = [(0.52,0.45),(0.66,0.62),(0.80,0.78),(0.94,0.90)]
    elif kind == "no":
        pre = [(0.06,0.30),(0.20,0.31),(0.34,0.30)]
        post = [(0.52,0.34),(0.66,0.36),(0.80,0.35),(0.94,0.37)]
    elif kind == "lod":
        pre = [(0.06,0.30),(0.20,0.33)]
        post = [(0.78,0.55),(0.94,0.72)]
        band(ctx-14, py0, 28, py1-py0, TAN, opacity=26)  # uncertainty band at CT
    else:  # ambiguous
        pre = [(0.05,0.40),(0.15,0.66),(0.25,0.32),(0.35,0.60)]
        post = [(0.55,0.50),(0.70,0.44),(0.85,0.55),(0.96,0.48)]
        band(px0, PY(0.72), px1-px0, PY(0.30)-PY(0.72), PURPLE, opacity=16)  # labile band

    prep = [(PX(a),PY(b)) for a,b in pre]
    postp = [(PX(a),PY(b)) for a,b in post]
    line(prep, ATLAS, sw=1.8, dashed=(kind=="lod"))
    if kind == "lod":
        line(postp, EVERGREEN, sw=1.8, dashed=True)
    else:
        line(postp, EVERGREEN, sw=1.8)
    for cx,cyv in prep: dot(cx,cyv,3.0, ATLAS)
    for cx,cyv in postp: dot(cx,cyv,3.0, EVERGREEN)

for i, c in enumerate(cards):
    x = xs4[i]
    rect(x, cardC_y, cw4, cardC_h, fill=c["tint"], stroke=BORDER_NEUTRAL, sw=1.1, r=14)
    # header: symbol chip + title
    rect(x+14, cardC_y+14, 20, 20, fill=c["color"], stroke=None, sw=0, r=6)
    T(x+24, cardC_y+29, c["sym"], 13, WHITE, anchor="middle", weight="bold")
    # title may be long -> size down for the indeterminate cards
    tsize = 13 if len(c["title"]) < 8 else 11
    T(x+42, cardC_y+22, c["title"].split(":")[0] + (":" if ":" in c["title"] else ""),
      tsize, c["color"], weight="bold")
    if ":" in c["title"]:
        T(x+42, cardC_y+36, c["title"].split(":")[1].strip(), tsize, c["color"], weight="bold")
        sub_y = cardC_y+52
    else:
        sub_y = cardC_y+40
    T(x+14, sub_y, c["sub"], 9.5, INK_SUB)
    # mini chart
    miniplot(x+6, cardC_y+64, cw4-12, 96, ["yes","no","lod","amb"][i])
    # caption
    for j, ln in enumerate(c["cap"]):
        T(x+cw4/2, cardC_y+186 + j*13, ln, 9.5, INK, anchor="middle")

# =============================================================================
# SERIALIZE -> SVG
# =============================================================================
def font_b64(fn):
    with open(os.path.join(FONT_DIR, fn), "rb") as f:
        return base64.b64encode(f.read()).decode()

svg = []
svg.append(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'viewBox="0 0 {W} {H}" font-family="Host Grotesk, sans-serif">')
svg.append('<defs><style>')
svg.append(f'@font-face{{font-family:"Host Grotesk";src:url(data:font/ttf;base64,{font_b64("HostGrotesk.ttf")}) format("truetype");}}')
svg.append(f'@font-face{{font-family:"Geist Mono";src:url(data:font/ttf;base64,{font_b64("GeistMono.ttf")}) format("truetype");}}')
svg.append('</style></defs>')
svg.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>')

def dash_for(sw): return f'{max(4,sw*3):.0f},{max(3,sw*2):.0f}'

for p in prims:
    o = p.get("opacity",100)/100.0
    if p["t"] == "rect":
        attrs = f'x="{p["x"]:.1f}" y="{p["y"]:.1f}" width="{p["w"]:.1f}" height="{p["h"]:.1f}" rx="{p["r"]}"'
        fill = p["fill"] or "none"
        st = f'stroke="{p["stroke"]}" stroke-width="{p["sw"]}"' if p["stroke"] else ''
        dash = f'stroke-dasharray="{dash_for(p["sw"])}"' if p["dashed"] else ''
        svg.append(f'<rect {attrs} fill="{fill}" fill-opacity="{o:.2f}" {st} {dash}/>')
    elif p["t"] == "ellipse":
        cx, cy = p["x"]+p["w"]/2, p["y"]+p["h"]/2
        fillc = p["fill"] if p["fill"] else "none"
        svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{p["w"]/2:.1f}" '
                   f'fill="{fillc}" stroke="{p["stroke"]}" stroke-width="{p["sw"]}"/>')
    elif p["t"] == "line":
        pts = " ".join(f'{x:.1f},{y:.1f}' for x,y in p["pts"])
        dash = f'stroke-dasharray="{dash_for(p["sw"])}"' if p["dashed"] else ''
        svg.append(f'<polyline points="{pts}" fill="none" stroke="{p["stroke"]}" '
                   f'stroke-width="{p["sw"]}" stroke-linecap="round" stroke-linejoin="round" {dash}/>')
    elif p["t"] == "text":
        fam = "Geist Mono, monospace" if p["font"]=="mono" else "Host Grotesk, sans-serif"
        anchor = {"start":"start","middle":"middle","end":"end"}[p["anchor"]]
        fw = "600" if p["weight"]=="bold" else "400"
        rot = ''
        ang = p.get("angle", 0)
        if ang:
            rot = f' transform="rotate({ang} {p["x"]:.1f} {p["y"]:.1f})"'
        svg.append(f'<text x="{p["x"]:.1f}" y="{p["y"]:.1f}" font-family=\'{fam}\' '
                   f'font-size="{p["size"]}" font-weight="{fw}" fill="{p["color"]}" '
                   f'text-anchor="{anchor}"{rot}>{html.escape(p["s"])}</text>')
svg.append('</svg>')
with open(os.path.join(HERE, "aug4_AKI_scale.svg"), "w") as f:
    f.write("\n".join(svg))

# =============================================================================
# SERIALIZE -> Excalidraw (native, editable)
# =============================================================================
def exc_color(c): return c if c else "transparent"
els = []
_seed = [7000]
def nxt():
    _seed[0] += 1
    return _seed[0]

def base_el(t, x, y, w, h, **kw):
    e = dict(id=f"el{nxt()}", type=t, x=round(x,2), y=round(y,2),
             width=round(w,2), height=round(h,2), angle=0,
             strokeColor=kw.get("strokeColor","#000000"),
             backgroundColor=kw.get("backgroundColor","transparent"),
             fillStyle="solid", strokeWidth=kw.get("strokeWidth",1),
             strokeStyle=kw.get("strokeStyle","solid"), roughness=0, opacity=kw.get("opacity",100),
             groupIds=[], frameId=None, roundness=kw.get("roundness",None),
             seed=nxt(), version=1, versionNonce=nxt(), isDeleted=False,
             boundElements=None, updated=1, link=None, locked=False)
    return e

for p in prims:
    op = p.get("opacity",100)
    if p["t"] == "rect":
        e = base_el("rectangle", p["x"], p["y"], p["w"], p["h"],
                    strokeColor=exc_color(p["stroke"]) if p["stroke"] else "transparent",
                    backgroundColor=exc_color(p["fill"]),
                    strokeWidth=max(0.5,p["sw"]),
                    strokeStyle="dashed" if p["dashed"] else "solid",
                    roundness=({"type":3} if p["r"] else None), opacity=op)
        els.append(e)
    elif p["t"] == "ellipse":
        e = base_el("ellipse", p["x"], p["y"], p["w"], p["h"],
                    strokeColor=exc_color(p["stroke"]), backgroundColor=exc_color(p["fill"]),
                    strokeWidth=p.get("sw",1), opacity=op)
        els.append(e)
    elif p["t"] == "line":
        xs_ = [x for x,_ in p["pts"]]; ys_ = [y for _,y in p["pts"]]
        ox, oy = min(xs_), min(ys_)
        e = base_el("line", ox, oy, max(xs_)-ox, max(ys_)-oy,
                    strokeColor=p["stroke"], strokeWidth=p["sw"],
                    strokeStyle="dashed" if p["dashed"] else "solid", opacity=op)
        e["points"] = [[round(x-ox,2), round(y-oy,2)] for x,y in p["pts"]]
        e["lastCommittedPoint"] = None
        e["startBinding"] = None; e["endBinding"] = None
        e["startArrowhead"] = None; e["endArrowhead"] = None
        els.append(e)
    elif p["t"] == "text":
        size = p["size"]
        w = cw(p["s"], size); hgt = size*1.25
        x = p["x"]
        if p["anchor"] == "middle": x = p["x"] - w/2; align="center"
        elif p["anchor"] == "end":  x = p["x"] - w;   align="right"
        else: align="left"
        e = base_el("text", x, p["y"]-size*0.9, w, hgt,
                    strokeColor=p["color"], opacity=op)
        e["angle"] = round(p.get("angle",0)*3.141592653589793/180.0, 4)
        e.update(dict(fontSize=size, fontFamily=(3 if p["font"]=="mono" else 2),
                      text=p["s"], textAlign=align, verticalAlign="top",
                      containerId=None, originalText=p["s"], autoResize=True,
                      lineHeight=1.25))
        els.append(e)

doc = dict(type="excalidraw", version=2, source="https://excalidraw.com",
           elements=els, appState=dict(gridSize=None, viewBackgroundColor="#ffffff"),
           files={})
with open(os.path.join(HERE, "aug4_AKI_scale.excalidraw"), "w") as f:
    json.dump(doc, f, indent=1)

print("wrote aug4_AKI_scale.svg and aug4_AKI_scale.excalidraw")
print("elements:", len(els), " prims:", len(prims))
