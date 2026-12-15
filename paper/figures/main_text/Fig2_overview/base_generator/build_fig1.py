#!/usr/bin/env python3
"""
CliniCARE-Bench Figure 1, restyled for a Nature submission in the Scale 2.0
brand system (brand.scale.com: Host Grotesk + Geist Mono; muted Evergreen /
Atlas / Tan / Purple / Slate palette). Emits a single layout to BOTH:
  * clinicare_fig1_scale.svg   -> print master (rsvg -> PDF, real brand fonts)
  * clinicare_fig1_scale.excalidraw -> editable master (Excalidraw)
Icon artwork is reused from the original figure (Lucide-style), recolored.
"""
import os, re, json, base64, html

HERE = os.path.dirname(os.path.abspath(__file__))
ICON_DIR = os.path.join(HERE, "icons")

# ---------------------------------------------------------------- brand tokens
INK      = "#111111"
INK_SUB  = "#454545"
INK_FAINT= "#6E6E6E"
WHITE    = "#FFFFFF"
GRAY_HAIR= "#D8DBDE"     # hairline borders
EVER  = "#193A29"   # Evergreen
ATLAS = "#273252"   # Atlas Blue
TAN   = "#8C7358"    # Foundry Tan (slightly deepened for text legibility)
TAN_ICON = "#A8927C"
PURPLE= "#79648C"   # Archive Purple
SLATE = "#5E7D96"    # Cloud Slate (deepened for legibility on white)

def _h2r(h): h=h.lstrip('#'); return tuple(int(h[i:i+2],16) for i in (0,2,4))
def _r2h(r): return '#'+''.join(f'{c:02X}' for c in r)
def tint(fg, amt, bg=WHITE):
    """amt=0 -> bg, amt=1 -> fg."""
    f,b=_h2r(fg),_h2r(bg)
    return _r2h(tuple(round((1-amt)*bb+amt*ff) for ff,bb in zip(f,b)))

SANS="Host Grotesk"
MONO="Geist Mono"

# --------------------------------------------------------------- icon handling
# Icons are Lucide-style: fill/stroke live on the ROOT <svg> and cascade to
# children. Keep the whole element (recolored + normalized stroke width) and
# just set its size/position; never strip the root or the cascade is lost.
_icon_cache={}
ICON_SW=1.7   # normalized stroke width (in the 24-unit icon space) for consistency
def icon_raw(name):
    if name not in _icon_cache:
        _icon_cache[name]=open(os.path.join(ICON_DIR, "image-"+name+".svg")).read()
    return _icon_cache[name]
def icon_prep(name,color,size,sw=ICON_SW):
    s=icon_raw(name)
    s=re.sub(r'stroke="#[0-9a-fA-F]{3,6}"', f'stroke="{color}"', s)
    s=re.sub(r'fill="#[0-9a-fA-F]{3,6}"', f'fill="{color}"', s)      # solid fills; fill="none" untouched
    s=re.sub(r'stroke-width="[^"]*"', f'stroke-width="{sw}"', s, count=1)
    s=re.sub(r'width="24" height="24"', f'width="{size:.2f}" height="{size:.2f}"', s)
    return s  # standalone <svg>, size applied
def icon_place_svg(name,x,y,size,color):
    return re.sub(r'<svg ', f'<svg x="{x:.2f}" y="{y:.2f}" ', icon_prep(name,color,size), count=1)
def icon_datauri(name,color,size):
    return "data:image/svg+xml;base64,"+base64.b64encode(icon_prep(name,color,size).encode()).decode()

def wrap(s, maxchars):
    words=s.split(); lines=[]; cur=""
    for w in words:
        if cur and len(cur)+1+len(w)>maxchars: lines.append(cur); cur=w
        else: cur=(cur+" "+w).strip()
    if cur: lines.append(cur)
    return lines

# ------------------------------------------------------------- layout registry
PRIMS=[]
def rrect(x,y,w,h,r=8,fill=WHITE,stroke=None,sw=1.0,dash=None):
    PRIMS.append(dict(t="rrect",x=x,y=y,w=w,h=h,r=r,fill=fill,stroke=stroke,sw=sw,dash=dash))
def line(x1,y1,x2,y2,stroke=GRAY_HAIR,sw=1.0,dash=None):
    PRIMS.append(dict(t="line",x1=x1,y1=y1,x2=x2,y2=y2,stroke=stroke,sw=sw,dash=dash))
def arrow(x1,y1,x2,y2,stroke=INK_SUB,sw=1.6):
    PRIMS.append(dict(t="arrow",x1=x1,y1=y1,x2=x2,y2=y2,stroke=stroke,sw=sw))
def text(x,y,s,size=14,color=INK,weight="normal",anchor="start",family="sans"):
    PRIMS.append(dict(t="text",x=x,y=y,s=s,size=size,color=color,weight=weight,anchor=anchor,family=family))
def icon(name,x,y,size,color):
    PRIMS.append(dict(t="icon",name=name,x=x,y=y,size=size,color=color))

# type scale (user units; canvas 1040w -> 183mm  => 1uu ~= 0.5pt)
LETTER=22; PTITLE=19; SUB=15.0; BODY=13.6; SMALL=12.6; TINY=11.8; CARDT=14.0

# ================================================================= canvas
W,H=1040,738
rrect(0,0,W,H,r=0,fill=WHITE)

def panel(x,y,w,h,accent):
    rrect(x,y,w,h,r=12,fill=WHITE,stroke=GRAY_HAIR,sw=1.1)
    line(x,y+0,x,y+h,stroke=accent,sw=0)  # placeholder (unused)
def panel_head(x,y,letter,title,accent):
    # accent tab + letter + title
    rrect(x, y-13, 6, 26, r=3, fill=accent, stroke=None)
    text(x+16, y+3, letter, size=LETTER, color=accent, weight="bold")
    text(x+16+LETTER*0.92, y+2, title, size=PTITLE, color=INK, weight="bold")

MARGIN=22
CX0=MARGIN; CX1=W-MARGIN   # 22 .. 1018

# ---------------------------------------------------------------- Panel A
Ax,Ay,Aw,Ah=CX0,10,CX1-CX0,244
rrect(Ax,Ay,Aw,Ah,r=12,fill=tint(ATLAS,0.03),stroke=GRAY_HAIR,sw=1.1)
panel_head(Ax+16,Ay+30,"A","Construction pipeline",ATLAS)

# 5 step cards, evenly spaced across the inner width
cardw=172; gap=26; cy=Ay+56; ch=Ah-56-16
xL=Ax+16
cxs=[xL + i*(cardw+gap) for i in range(5)]
step_titles=["1  Scenario development","2  Case instantiation","3  Multi-model adjudication",
             "4  Clinical board calibration","5  Calibrated reference labels"]
def card_title(cx,txt,accent):
    for k,ln in enumerate(wrap(txt,18)[:2]):
        text(cx+14, cy+21+k*15, ln, size=CARDT, color=accent, weight="bold")
for i,cx in enumerate(cxs):
    is_out = (i==4)
    rrect(cx,cy,cardw,ch,r=9,fill=(tint(TAN_ICON,0.14) if is_out else WHITE),
          stroke=(TAN_ICON if is_out else GRAY_HAIR),sw=1.3 if is_out else 1.0)
    card_title(cx, step_titles[i], TAN if is_out else ATLAS)
    if i<4:
        ax0=cx+cardw+5; axc=cy+ch/2
        arrow(ax0, axc, ax0+gap-9, axc, stroke=ATLAS, sw=1.7)

# A1: 5 requirement rows w/ icons
a1x=cxs[0]; rows=[("clicon0","Clinical query"),("clicon1","Adjudication criteria"),
                  ("clicon2","Evidence & grounding"),("clicon3","Process rubric"),
                  ("clicon4","Applicable policy")]
ry=cy+62
for ic,lab in rows:
    icon(ic, a1x+16, ry-11, 15, ATLAS)
    text(a1x+38, ry, lab, size=SMALL, color=INK_SUB)
    ry+=21

# A2
a2x=cxs[1]
icon("clicon5", a2x+cardw/2-31, cy+54, 26, ATLAS)
icon("clicon6", a2x+cardw/2+6,  cy+54, 26, ATLAS)
text(a2x+cardw/2, cy+100, "25 scenarios", size=BODY, color=INK, anchor="middle")
text(a2x+cardw/2, cy+116, "× 30 patients", size=BODY, color=INK, anchor="middle")
line(a2x+30, cy+128, a2x+cardw-30, cy+128, stroke=TAN_ICON, sw=1.2)
text(a2x+cardw/2, cy+148, "= 750 cases", size=SUB, color=TAN, anchor="middle", weight="bold", family="mono")

# A3
a3x=cxs[2]
for k in range(3):
    icon("clicon9", a3x+cardw/2-42+k*30, cy+56, 26, ATLAS)
text(a3x+cardw/2, cy+104, "Case-level reference", size=SMALL, color=INK_SUB, anchor="middle")
text(a3x+cardw/2, cy+120, "reports drafted", size=SMALL, color=INK_SUB, anchor="middle")
text(a3x+cardw/2, cy+136, "(majority agreement)", size=SMALL, color=INK_FAINT, anchor="middle")

# A4
a4x=cxs[3]
for k in range(3):
    icon("clicon12", a4x+cardw/2-48+k*22, cy+56, 23, ATLAS)
icon("clicon13", a4x+cardw/2+26, cy+56, 26, ATLAS)
text(a4x+cardw/2, cy+104, "Stratified subset", size=SMALL, color=INK_SUB, anchor="middle")
text(a4x+cardw/2, cy+120, "reviewed by", size=SMALL, color=INK_SUB, anchor="middle")
text(a4x+cardw/2, cy+136, "independent clinicians", size=SMALL, color=INK_SUB, anchor="middle")

# A5: 3 sub-rows
a5x=cxs[4]
text(a5x+cardw/2, cy+50, "Case-level labels for scoring", size=TINY, color=INK_FAINT, anchor="middle")
subs=[("clicon14","Clinician-reviewed","calibration subset"),
      ("clicon15","Model-assisted labels","for remaining cases"),
      ("clicon16","Direct adjudication","for unresolved cases")]
sy=cy+58
for ic,l1,l2 in subs:
    rrect(a5x+12, sy, cardw-24, 30, r=6, fill=WHITE, stroke=tint(TAN_ICON,0.55), sw=1.0)
    icon(ic, a5x+19, sy+7, 16, TAN)
    text(a5x+41, sy+12, l1, size=TINY, color=INK, weight="bold")
    text(a5x+41, sy+24, l2, size=TINY-0.4, color=INK_SUB)
    sy+=36

# ---------------------------------------------------------------- Panel B
By,Bh=Ay+Ah+14,242
rrect(CX0,By,Aw,Bh,r=12,fill=tint(PURPLE,0.035),stroke=GRAY_HAIR,sw=1.1)
panel_head(CX0+16,By+30,"B","Evaluation of a candidate agent  ·  per case",PURPLE)

bcy=By+52; bch=Bh-52-16
# B1 Agent input
b1x=CX0+16; b1w=210
rrect(b1x,bcy,b1w,bch,r=9,fill=WHITE,stroke=GRAY_HAIR,sw=1.0)
text(b1x+14,bcy+22,"1  Agent input",size=SUB-0.5,color=PURPLE,weight="bold")
icon("clicon17", b1x+14, bcy+34, 22, PURPLE)
icon("clicon18", b1x+46, bcy+34, 22, PURPLE)
b1=["Concise clinical query","Patient & encounter IDs","Access to governed env."]
byy=bcy+84
for s in b1:
    text(b1x+18,byy,"•",size=BODY,color=PURPLE)
    text(b1x+30,byy,s,size=SMALL,color=INK_SUB)
    byy+=24

# B2 Environment
b2x=b1x+b1w+14; b2w=492
rrect(b2x,bcy,b2w,bch,r=9,fill=WHITE,stroke=GRAY_HAIR,sw=1.0)
text(b2x+b2w/2,bcy+22,"2  Governed, clinician-verifiable environment",size=SUB-0.5,color=PURPLE,weight="bold",anchor="middle")
steps=[("clicon19","Retrieve","evidence (EHR)"),
       ("clicon20","Compute","as needed"),
       ("clicon21","Retrieve","policy"),
       ("clicon22","Cite evidence","& policy"),
       ("clicon23","Apply criteria","& adjudicate")]
inpad=18; usable=b2w-2*inpad; n=len(steps)
scx=[b2x+inpad+ (j+0.5)*usable/n for j in range(n)]
sicy=bcy+42
for j,(ic,l1,l2) in enumerate(steps):
    icon(ic, scx[j]-12, sicy, 24, PURPLE)
    text(scx[j], sicy+40, l1, size=TINY-0.6, color=INK, anchor="middle")
    text(scx[j], sicy+52, l2, size=TINY-0.6, color=INK_SUB, anchor="middle")
    if j<n-1:
        mid=(scx[j]+scx[j+1])/2
        arrow(mid-9, sicy+12, mid+9, sicy+12, stroke=PURPLE, sw=1.5)
# trace strip
tsy=bcy+bch-50
rrect(b2x+16, tsy, b2w-32, 40, r=8, fill=tint(PURPLE,0.06), stroke=tint(PURPLE,0.4), sw=1.0)
icon("clicon6", b2x+26, tsy+9, 22, PURPLE)
icon("clicon6", b2x+b2w-48, tsy+9, 22, PURPLE)
text(b2x+b2w/2, tsy+15, "Logged & replayable trace", size=TINY, color=PURPLE, weight="bold", anchor="middle")
text(b2x+b2w/2, tsy+30, "tool calls  ·  records  ·  computations  ·  policy passages  ·  report",
     size=TINY-0.6, color=INK_SUB, anchor="middle")

# B3 Agent output
b3x=b2x+b2w+14; b3w=CX1-16-b3x
rrect(b3x,bcy,b3w,bch,r=9,fill=tint(TAN_ICON,0.14),stroke=TAN_ICON,sw=1.3)
text(b3x+b3w/2,bcy+22,"3  Agent output",size=SUB-0.5,color=TAN,weight="bold",anchor="middle")
text(b3x+b3w/2,bcy+39,"Four-way verdict",size=SMALL,color=INK_SUB,anchor="middle")
verd=[("clicon16","Yes",None,EVER,27),("clicon28","No",None,ATLAS,27),
      ("clicon35","Indeterminate:","lack of data",SLATE,33),
      ("clicon4","Indeterminate:","medically ambiguous",SLATE,33)]
vy=bcy+54
for ic,l1,l2,col,hgt in verd:
    if l2 is None:
        icon(ic, b3x+16, vy, 19, col)
        text(b3x+44, vy+14, l1, size=BODY, color=INK)
    else:
        icon(ic, b3x+16, vy+1, 19, col)
        text(b3x+44, vy+9, l1, size=SMALL, color=INK)
        text(b3x+44, vy+22, l2, size=SMALL, color=INK_SUB)
    vy+=hgt

# ---------------------------------------------------------------- Panel C
Cy,Chh=By+Bh+14,196
rrect(CX0,Cy,Aw,Chh,r=12,fill=tint(EVER,0.035),stroke=GRAY_HAIR,sw=1.1)
panel_head(CX0+16,Cy+30,"C","Evaluation framework",EVER)

ccy=Cy+50; cch=Chh-50-14
# C-left per-run
clx=CX0+16; clw=600
rrect(clx,ccy,clw,cch,r=9,fill=WHITE,stroke=GRAY_HAIR,sw=1.0)
text(clx+clw/2,ccy+22,"Per-run scoring against reference labels",size=SMALL,color=EVER,weight="bold",anchor="middle")
crit=[("clicon31","Verdict","correctness","Is the final label correct?"),
      ("clicon32","Abstention","behavior","Appropriate indeterminate use"),
      ("clicon33","Evidence","grounding","Claims backed by patient evidence"),
      ("clicon34","Process","adherence","Weighted MUST / MUST-NOT rubric"),
      ("clicon13","Policy","grounding","Right policy cited and applied")]
colw=clw/5
for j,(ic,l1,l2,d) in enumerate(crit):
    cxj=clx+j*colw
    if j>0: line(cxj, ccy+36, cxj, ccy+cch-12, stroke=GRAY_HAIR, sw=0.9)
    midx=cxj+colw/2
    icon(ic, midx-11, ccy+40, 22, EVER)
    text(midx, ccy+78, l1, size=TINY, color=INK, weight="bold", anchor="middle")
    text(midx, ccy+90, l2, size=TINY, color=INK, weight="bold", anchor="middle")
    dyy=ccy+108
    for ln in wrap(d,20)[:2]:
        text(midx, dyy, ln, size=TINY-1.2, color=INK_FAINT, anchor="middle"); dyy+=11.5

# C-right aggregate
crx=clx+clw+14; crw=CX1-16-crx
rrect(crx,ccy,crw,cch,r=9,fill=WHITE,stroke=GRAY_HAIR,sw=1.0)
text(crx+crw/2,ccy+22,"Aggregate evaluation",size=SMALL,color=EVER,weight="bold",anchor="middle")
line(crx+crw/2, ccy+36, crx+crw/2, ccy+cch-12, stroke=GRAY_HAIR, sw=0.9)
agg=[("clicon15","Scenario-level","performance",["Macro-average across","scenarios, reasoning","skills, and domains"]),
     ("clicon37","Reliability","& efficiency",["avg@k, pass^k;  turns,","tool calls, tokens,","latency, cost"])]
for j,(ic,l1,l2,ds) in enumerate(agg):
    midx=crx+(j+0.5)*crw/2
    icon(ic, midx-12, ccy+42, 24, EVER)
    text(midx, ccy+82, l1, size=TINY, color=INK, weight="bold", anchor="middle")
    text(midx, ccy+94, l2, size=TINY, color=INK, weight="bold", anchor="middle")
    dyy=ccy+112
    for ln in ds:
        text(midx, dyy, ln, size=TINY-1.2, color=INK_FAINT, anchor="middle"); dyy+=11.5

# ============================================ font outliner (glyph -> vector)
# rsvg/cairo mislabels & mis-subsets the variable Host Grotesk as "Helvetica"
# in PDF output. Outlining text to paths using the STATIC HG instances yields a
# self-contained PDF with the true brand glyphs and zero font dependency.
from fontTools import ttLib
from fontTools.varLib.instancer import instantiateVariableFont
from fontTools.pens.svgPathPen import SVGPathPen
FDIR=os.path.join(HERE, "fonts")  # bundled copy
def _load(path, wght=None):
    f=ttLib.TTFont(os.path.join(FDIR,path))
    if wght is not None and "fvar" in f:
        instantiateVariableFont(f, {"wght":wght}, inplace=True)
    gs=f.getGlyphSet()
    return dict(gs=gs, names=set(gs.keys()), cmap=f.getBestCmap(),
                upm=f["head"].unitsPerEm, metrics=f["hmtx"].metrics)
FONTS={("sans","normal"):_load("HGStatic-Regular.ttf"),
       ("sans","bold"):  _load("HGStatic-Bold.ttf"),
       ("mono","normal"):_load("GeistMono.ttf",400),
       ("mono","bold"):  _load("GeistMono.ttf",700)}
def text_paths(s,x,y,size,color,weight,anchor,family):
    F=FONTS[(family,weight)]; upm=F["upm"]; scale=size/upm
    cmap=F["cmap"]; gs=F["gs"]; met=F["metrics"]; names=F["names"]
    def adv(ch):
        g=cmap.get(ord(ch));  return (met[g][0] if g in met else upm*0.33)
    total=sum(adv(ch) for ch in s)*scale
    penx = x - (total/2 if anchor=="middle" else total if anchor=="end" else 0)
    out=[]
    for ch in s:
        g=cmap.get(ord(ch))
        if g and g in names:
            pen=SVGPathPen(gs); gs[g].draw(pen); d=pen.getCommands()
            if d.strip():
                out.append(f'<path d="{d}" fill="{color}" transform="translate({penx:.2f} {y:.2f}) scale({scale:.5f} {-scale:.5f})"/>')
            penx+=met[g][0]*scale
        else:
            penx+=upm*0.33*scale
    return out

# ================================================================= SVG emit
def esc(s): return html.escape(s, quote=True)
def svg_font(fam): return MONO if fam=="mono" else SANS
def dash_attr(d): return f' stroke-dasharray="{d}"' if d else ""

def emit_svg(outline):
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="183mm" height="{183*H/W:.2f}mm" font-family="{SANS}">']
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="{WHITE}"/>')
    for p in PRIMS:
        t=p["t"]
        if t=="rrect":
            if p["fill"]==WHITE and p["r"]==0 and p["stroke"] is None: continue
            st=f' stroke="{p["stroke"]}" stroke-width="{p["sw"]}"' if p["stroke"] else ""
            parts.append(f'<rect x="{p["x"]:.2f}" y="{p["y"]:.2f}" width="{p["w"]:.2f}" height="{p["h"]:.2f}" rx="{p["r"]}" fill="{p["fill"]}"{st}{dash_attr(p["dash"])}/>')
        elif t=="line":
            if p["sw"]==0: continue
            parts.append(f'<line x1="{p["x1"]:.2f}" y1="{p["y1"]:.2f}" x2="{p["x2"]:.2f}" y2="{p["y2"]:.2f}" stroke="{p["stroke"]}" stroke-width="{p["sw"]}"{dash_attr(p["dash"])}/>')
        elif t=="arrow":
            col=p["stroke"]; mid=f'arrowh_{col.strip("#")}'
            parts.append(f'<line x1="{p["x1"]:.2f}" y1="{p["y1"]:.2f}" x2="{p["x2"]-4:.2f}" y2="{p["y2"]:.2f}" stroke="{col}" stroke-width="{p["sw"]}" marker-end="url(#{mid})"/>')
        elif t=="text":
            if outline:
                parts.extend(text_paths(p["s"],p["x"],p["y"],p["size"],p["color"],p["weight"],p["anchor"],p["family"]))
            else:
                w=700 if p["weight"]=="bold" else 400
                parts.append(f'<text x="{p["x"]:.2f}" y="{p["y"]:.2f}" font-size="{p["size"]}" fill="{p["color"]}" font-weight="{w}" text-anchor="{p["anchor"]}" font-family="{svg_font(p["family"])}">{esc(p["s"])}</text>')
        elif t=="icon":
            parts.append(icon_place_svg(p["name"],p["x"],p["y"],p["size"],p["color"]))
    acols=set(p["stroke"] for p in PRIMS if p["t"]=="arrow")
    defs=['<defs>']
    for col in acols:
        mid=f'arrowh_{col.strip("#")}'
        defs.append(f'<marker id="{mid}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M1 1 L8 5 L1 9" fill="none" stroke="{col}" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></marker>')
    defs.append('</defs>')
    parts.insert(1, "\n".join(defs))
    parts.append("</svg>")
    return "\n".join(parts)

open("clinicare_fig1_scale.svg","w").write(emit_svg(outline=False))        # live text (Host Grotesk)
open("clinicare_fig1_scale_print.svg","w").write(emit_svg(outline=True))   # outlined -> PDF
print("wrote svg (live + print)")

# ================================================================= Excalidraw emit
_seed=[1000]
def nid():
    _seed[0]+=1; return f"el{_seed[0]}"
def rnd():
    _seed[0]+=7; return (_seed[0]*2654435761) % (2**31)
CW={"sans":0.53,"mono":0.60}
els=[]; files={}
def base(el):
    el.update(dict(angle=0,strokeStyle="solid",opacity=100,groupIds=[],frameId=None,
                   roundness=None,seed=rnd(),version=1,versionNonce=rnd(),isDeleted=False,
                   boundElements=None,updated=1,link=None,locked=False))
    return el
for p in PRIMS:
    t=p["t"]
    if t=="rrect":
        if p["fill"]==WHITE and p["r"]==0 and p["stroke"] is None:
            continue
        els.append(base(dict(id=nid(),type="rectangle",x=p["x"],y=p["y"],width=p["w"],height=p["h"],
            strokeColor=p["stroke"] or "transparent",backgroundColor=p["fill"],fillStyle="solid",
            strokeWidth=max(p["sw"],0.5),roughness=0,
            roundness=({"type":3} if p["r"]>0 else None))))
    elif t=="line":
        if p["sw"]==0: continue
        els.append(base(dict(id=nid(),type="line",x=p["x1"],y=p["y1"],
            width=p["x2"]-p["x1"],height=p["y2"]-p["y1"],
            strokeColor=p["stroke"],backgroundColor="transparent",fillStyle="solid",
            strokeWidth=max(p["sw"],0.5),roughness=0,
            points=[[0,0],[p["x2"]-p["x1"],p["y2"]-p["y1"]]],lastCommittedPoint=None,
            startBinding=None,endBinding=None,startArrowhead=None,endArrowhead=None)))
    elif t=="arrow":
        els.append(base(dict(id=nid(),type="arrow",x=p["x1"],y=p["y1"],
            width=p["x2"]-p["x1"],height=p["y2"]-p["y1"],
            strokeColor=p["stroke"],backgroundColor="transparent",fillStyle="solid",
            strokeWidth=max(p["sw"],0.5),roughness=0,
            points=[[0,0],[p["x2"]-p["x1"],p["y2"]-p["y1"]]],lastCommittedPoint=None,
            startBinding=None,endBinding=None,startArrowhead=None,endArrowhead="arrow")))
    elif t=="text":
        # Geometry is shared with the SVG (same coordinate units), so Excalidraw
        # fontSize == SVG font-size. Width from real HG metrics (+slack so the
        # box never wraps), box anchored per alignment so centering survives the
        # app substituting its own sans for Host Grotesk.
        fs=p["size"]
        F=FONTS[(p["family"],p["weight"])]; sc=fs/F["upm"]
        tw=sum((F["metrics"][F["cmap"][ord(c)]][0] if F["cmap"].get(ord(c)) in F["metrics"] else F["upm"]*0.33)
               for c in p["s"])*sc
        w=tw*1.16+4; hgt=fs*1.25
        x=p["x"]; ta="left"
        if p["anchor"]=="middle": x=p["x"]-w/2; ta="center"
        elif p["anchor"]=="end": x=p["x"]-w; ta="right"
        y=p["y"]-fs*0.80
        els.append(base(dict(id=nid(),type="text",x=x,y=y,width=w,height=hgt,
            strokeColor=p["color"],backgroundColor="transparent",fillStyle="solid",
            strokeWidth=1,roughness=0,fontSize=fs,
            fontFamily=(3 if p["family"]=="mono" else 2),
            text=p["s"],originalText=p["s"],textAlign=ta,verticalAlign="top",
            autoResize=False,containerId=None,lineHeight=1.25)))
    elif t=="icon":
        durl=icon_datauri(p["name"],p["color"],p["size"])
        fid=f'file{rnd()}'
        files[fid]=dict(mimeType="image/svg+xml",id=fid,dataURL=durl,created=1,lastRetrieved=1)
        els.append(base(dict(id=nid(),type="image",x=p["x"],y=p["y"],width=p["size"],height=p["size"],
            strokeColor="transparent",backgroundColor="transparent",fillStyle="solid",
            strokeWidth=1,roughness=0,fileId=fid,status="saved",scale=[1,1],crop=None)))

doc=dict(type="excalidraw",version=2,source="https://excalidraw.com",
         elements=els,
         appState=dict(gridSize=None,viewBackgroundColor=WHITE),
         files=files)
open("clinicare_fig1_scale.excalidraw","w").write(json.dumps(doc,indent=2))
print("wrote excalidraw:",len(els),"elements",len(files),"icons")
