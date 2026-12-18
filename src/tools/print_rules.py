"""Build the print version of WP0288 Figure 1 from the original vector artwork.

Run at the WP0288 root. The separate screen infographic and its fonts are unchanged.
"""
from pathlib import Path
import argparse
import csv
import importlib.util
import itertools
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from html import escape

import fitz
import numpy as np

ROOT = Path.cwd()
ART = ROOT / "experiments/checks/infographic/build.py"
DATA = ROOT / "experiments/fast_cycles/data"
SOURCE = importlib.util.spec_from_file_location("daisy_art",ART)
art = importlib.util.module_from_spec(SOURCE)
SOURCE.loader.exec_module(art)
NAVY, INK, SLATE, TEAL, BLUE, RUST = art.NAVY, art.INK, art.MUTED, art.TEAL, art.BLUE, art.RUST
GOLD = "#875700"
WIDTH, HEIGHT = 1248, 1135
SANS = "IBM Plex Sans Condensed"
SERIF = "STIX Two Text"
MAIN = art.MAIN


def text(x,y,label,size=20,color=INK,anchor="start",weight=500,family=SANS):
    return (f'<text x="{x:g}" y="{y:g}" font-family="{family}" font-size="{size:g}" '
            f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(label)}</text>')


def group(x,y,body):
    return f'<g transform="translate({x} {y})">{body}</g>'


def artwork(svg):
    """Reuse the illustrated shapes and plotted coordinates with labels set for print."""
    scene = ET.fromstring(svg)
    return "".join(ET.tostring(node,encoding="unicode") for node in scene if node.tag!="text")


def panel(x,y,letter,title,drawing,explanation):
    top=(f'<circle cx="19" cy="19" r="17.5" fill="white" stroke="{NAVY}" stroke-width="2.5"/>'
         +text(19,27,letter,23,NAVY,"middle",700)+text(51,29,title,30,NAVY,weight=700))
    lines="".join(text(0,325+27*j,t,22,INK,weight=400,family=SERIF) for j,t in enumerate(explanation))
    return group(x,y,top+group(0,47,drawing)+lines)


def radiation():
    return (artwork(art.panel_planet())
            +text(58,125,"Star",22,GOLD,"middle",600)
            +text(173,32,"Incoming starlight",22,GOLD,weight=600)
            +text(397,32,"Reflected light",22,SLATE,weight=600)
            +text(520,103,"Heat emitted",22,RUST,"middle",600)
            +text(300,233,"Absorbed light warms the surface",21,NAVY,"middle"))


# Panels B and C compare the same two shades at equal abundance.
DARK_ALBEDO, LIGHT_ALBEDO = .15, .85
OFFSET = art.Q * (LIGHT_ALBEDO - DARK_ALBEDO) / 2
COLD, HOT = 283., 308.


def thermal():
    """Each daisy is displaced by the same amount from the changing planetary mean."""
    out = text(300,35,"Planet",24,NAVY,"middle",700)
    for x,label,shade in [(75,"Light daisy",art.LIGHT),(525,"Dark daisy",art.DARK)]:
        out += art.daisy(x-59,27,17,shade)
        out += text(x+17,35,label,22,INK,"middle",600)
    for y,t,color,fill in [(106,COLD,BLUE,"#E7F1FB"),(211,HOT,RUST,"#FCEDDF")]:
        out += (f'<rect x="239" y="{y-27}" width="122" height="54" rx="8" fill="{fill}"/>'
                + text(300,y+9,f"{t:g} K",28,color,"middle",700))
        for sign,x in [(-1,75),(1,525)]:
            out += art.arrow(300+sign*69,y,300+sign*164,y,NAVY,2.4,9)
            change = "−" if sign<0 else "+"
            out += text(300+sign*116,y-10,f"{change}{OFFSET:g} K",21,SLATE,"middle",600)
            out += text(x,y+9,f"{t+sign*OFFSET:g} K",27,INK,"middle",600)
    return out


def growth():
    """The horizontal coordinate is the temperature shared by the two daisies."""
    def x(t):
        return 62+(t-art.TOPT+26)*10
    def y(w):
        return 184-117*w
    out = text(0,23,"Reproductive weight",21,NAVY,weight=600)
    out += (f'<path d="M62 65 V184 H582" stroke="{art.STEEL}" stroke-width="1.7" fill="none"/>'
            +f'<path d="M62 {y(.5)} H582 M62 67 H582" stroke="#D8E0E2" stroke-width="1.2"/>')
    for w in [0,.5,1.]:
        out += text(48,y(w)+6.5,f"{w:g}",20,SLATE,"end")
    for t,col in [(COLD,BLUE),(art.TOPT,TEAL),(HOT,RUST)]:
        out += (f'<path d="M{x(t)} 67 V187" stroke="{col}" stroke-width="1.5" stroke-dasharray="3 4"/>'
                + text(x(t),213,f"{t:g}",21,col,"middle",600))
    out += text(322,246,"Planetary temperature (K)",22,NAVY,"middle",600)
    for delta,label,ink,shade,label_x in [
            (OFFSET,"Dark daisy",NAVY,art.DARK,181),
            (-OFFSET,"Light daisy",TEAL,art.LIGHT,467)]:
        # The weight stays zero beyond the two ends of the growth curve.
        center = art.TOPT - delta
        pts = " ".join(f"{x(t):.2f},{y(art.growth(t+delta)):.2f}"
                       for t in [art.TOPT-26, *np.linspace(center-art.HALF,center+art.HALF,121), art.TOPT+26])
        style = '' if delta>0 else ' stroke-dasharray="11 5"'
        out += (f'<polyline points="{pts}" stroke="{ink}" fill="none" stroke-width="4"{style}/>'
                +art.daisy(label_x-60,44,15,shade)
                +text(label_x+13,51,label,21,ink,"middle",600)
                +f'<path d="M{label_x-124} 44 h40" stroke="{ink}" stroke-width="4"{style}/>')
        for t in [COLD,HOT]:
            w=art.growth(t+delta)
            assert round(w,1) == (.9 if (t==COLD)==(delta>0) else 0)
            out += f'<circle cx="{x(t)}" cy="{y(w)}" r="5.7" fill="{ink}" stroke="white" stroke-width="1.5"/>'
    return out


def replacement():
    out=artwork(art.panel_replacement())
    for y,tag,color in ((35,"1   Death",RUST),(126,"2   Birth",TEAL),(202,"3   Inheritance",NAVY)):
        out+=text(0,y,tag,22,color,weight=700)
    prop=MAIN['replaced']
    out+=text(0,68,f"At each update, 800 of 8,000 daisies ({prop:.0%}) die at random.",20)
    out+=text(0,160,"Twice the weight gives twice the chance of filling each site.",20)
    out+=text(0,242,"The offspring inherits its parent’s shade with a small change.",20)
    return out


def feedback():
    out=artwork(art.panel_pushpull())
    for x,side,color,who,what,result in [
        (118,"Cold planet",BLUE,"Dark daisies","More light absorbed","Warming"),
        (366,"Hot planet",RUST,"Light daisies","More light reflected","Cooling")]:
        out+=text(x,17,side,22,color,"middle",700)
        out+=text(x,86,who,21,INK,"middle",600)
        out+=text(x,107,"leave more offspring",20,INK,"middle")
        out+=text(x,161,what,21,INK,"middle")
        out+=text(x-36,220,result,22,RUST if side=="Cold planet" else BLUE,weight=700)
    return group(57,11,out)


def step_errors():
    """Compare the gray founders and the descendants of the same 83 histories."""
    life = 1/MAIN['replaced']
    assert life == MAIN['lifetime'] == 10 and MAIN['response']==2
    assert MAIN['cycle']==30 and MAIN['cycles']==46
    end = MAIN['cycle']*MAIN['cycles']
    with (DATA/"intact.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["condition"]=="training" and int(r["time"]) in (0,end)]
    samples=[]
    seeds={r["seed"] for r in rows}
    assert len(seeds)==83
    for date in (0,end):
        cohort=sorted((r for r in rows if int(r["time"])==date),key=lambda r:r["seed"])
        assert len(cohort)==len(seeds) and {r["seed"] for r in cohort}==seeds
        assert all(int(r["complete"])==2 and int(r["settling"])==life for r in cohort)
        samples.append(np.array([[float(r[f"error{i}"]) for i in range(3)] for r in cohort]))
    founders,exposed=samples
    assert np.all(founders == founders[:,[0]])
    assert np.all(exposed[:,0]>0) and np.all(exposed[:,1:] < exposed[:,[0]]/2)
    # Check the plotted errors and the first change in albedo against
    # the two temperature trials in Section 4.3.
    with (ROOT/"experiments/controls/data/consequence.csv").open() as f:
        records={(r["seed"],int(r["sign"]),int(r["step"])):r for r in csv.DictReader(f)
                 if r["signal"]=="closed" and int(r["step"])<=2}
    assert len(records)==len(seeds)*2*3
    def series(field):
        return np.array([[[float(records[seed,sign,i][field]) for i in range(3)]
                          for sign in (-1,1)] for seed in sorted(seeds)])
    temperatures=series("T")
    rebuilt=np.sqrt(np.mean((temperatures-art.TOPT)**2,axis=1))
    np.testing.assert_allclose(rebuilt,exposed,atol=1.e-12,rtol=0.)
    for values,expected in [(100*series("A"),[-4.5,2.7]),(temperatures,[8.4,-5.7])]:
        change=np.median(values[:,:,1]-values[:,:,0],axis=0)
        np.testing.assert_array_equal(change.round(1),expected)
    reduction=100*(1-exposed[:,1]/exposed[:,0])
    assert round(float(np.median(reduction)),1)==78.6
    medians=np.median(samples,axis=1)
    np.testing.assert_array_equal(medians.round(1),[[8.9,8.9,8.9],[9.1,2.0,1.3]])
    return medians


def response():
    """Compare the two populations only at observed update boundaries."""
    medians=step_errors()
    colors=("#8594A4",TEAL)
    out=text(0,20,"Temperature error (K)",21,NAVY,weight=600)
    for x,label,col in [(224,"Gray founders",colors[0]),(415,f"After {MAIN['cycles']} cycles",colors[1])]:
        out += (f'<rect x="{x}" y="5" width="21" height="15" fill="{col}"/>'
                +text(x+30,20,label,20,INK,weight=500))
    for tick in (0,5,10):
        y=189-12*tick
        col=art.STEEL if tick==0 else "#DBE3E4"
        end=57 if tick==10 else 581
        out += (f'<path d="M47 {y} H{end}" fill="none" stroke="{col}" stroke-width="1.5"/>'
                +text(36,y+6,str(tick),20,SLATE,"end"))
    for j in range(3):
        center=134+j*180
        out+=text(center,214,str(j),21,NAVY,"middle",600)
        for k,col in enumerate(colors):
            value=medians[k,j]
            h=12*value
            x=center-60+64*k
            out += (f'<rect x="{x}" y="{189-h:.2f}" width="56" height="{h:.2f}" fill="{col}"/>'
                    +text(x+28,181-h,f"{value:.1f}",22,INK if k==0 else TEAL,"middle",600))
    return out+text(313,244,"Updates since the light changed",22,NAVY,"middle",600)


def diagram():
    rows=[
        ("A","The planet absorbs starlight",radiation(),
         ("A darker surface absorbs more of the incoming light.", "At equilibrium the planet emits as much as it absorbs.")),
        ("B","Each daisy warms with the planet",thermal(),
         ("Here the two shades cover equal areas. When the planet", "warms by 25 K, each daisy also warms by 25 K.")),
        ("C","Warming reverses the advantage",growth(),
         ("When the planet is at 283 K, only dark daisies reproduce.", "At 308 K, only light daisies reproduce.")),
        ("D","Daisies compete for each vacant site",replacement(),
         ("In the main experiment we take one temperature reading", "per update, ten per mean lifetime and thirty per cycle.")),
        ("E","Daisies warm or cool the planet",feedback(),
         ("Warming reduces the advantage of dark daisies.", "Cooling reduces the advantage of light daisies.")),
        ("F","The response to 12% more or less light",response(),
         ("The first reading is at the change in light. By the next", "reading, 10% of the daisies have been replaced."))]
    body="".join(panel(3+642*(j%2),5+381*(j//2),*row) for j,row in enumerate(rows))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}">'
            f'<rect width="100%" height="100%" fill="white"/>{body}</svg>')


def render(out):
    env=dict(os.environ,PANGOCAIRO_BACKEND="fc",SOURCE_DATE_EPOCH="1797465600")
    with tempfile.TemporaryDirectory() as work:
        fonts=set()
        for font in ["IBMPlexSansCondensed-Regular.otf","STIXTwoText-Regular.otf"]:
            path=Path(subprocess.check_output(["kpsewhich",font],text=True).strip())
            fonts.add(path.parent)
        config=Path(work)/'fonts.conf'
        config.write_text('<fontconfig>'+''.join(f'<dir>{escape(str(d))}</dir>' for d in sorted(fonts))
                          +f'<cachedir>{escape(work)}</cachedir></fontconfig>')
        env["FONTCONFIG_FILE"]=str(config)
        subprocess.run(["rsvg-convert","-f","pdf1.5","-o",str(out)],input=diagram().encode(),env=env,check=True)


def inspect(path):
    with fitz.open(path) as doc:
        page=doc[0]
        assert len(doc)==1 and not page.get_images()
        assert doc.metadata["format"]=="PDF 1.5"  # accepted by both LaTeX drivers
        factor=(160*72/25.4)/page.rect.width
        # The BCOM text width is 160 mm. The journal's full width is larger.
        boxes=[]
        for span in page.get_texttrace():
            if not span['chars']:
                continue
            # Cairo may issue one span for several unrelated SVG text labels.
            # Group only contiguous glyphs on the same baseline.
            group=[]
            for char in span['chars']:
                box=fitz.Rect(char[3])
                if group and (abs(box.y0-last.y0)>.5 or box.x0-last.x1 > .75*span['size']
                              or box.x0<last.x0-.5):
                    group=[]
                if not group:
                    group=[box,"",span['size']*factor]
                    boxes.append(group)
                group[0]|=box
                group[1]+=chr(char[0])
                last=box
        issues=[]
        for box,label,pt in boxes:
            if not page.rect.contains(box):
                issues.append(('outside',label,box))
            if pt<7.:
                issues.append(('font',label,pt))
        for (u,a,_),(v,b,_) in itertools.combinations(boxes,2):
            overlap=(u&v).get_area()/min(u.get_area(),v.get_area())
            if overlap>.04:
                issues.append(('overlap',a,b,round(overlap,2)))
        print(len(boxes),'text spans. Minimum size at 160 mm:',round(min(v for _,_,v in boxes),2),'points.')
        for item in issues:
            print(item)
        if issues:
            raise ValueError("Check print geometry.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    render(args.out)
    inspect(args.out)
