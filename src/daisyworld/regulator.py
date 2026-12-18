"""The regulator and its matched null in the binary irradiance test."""
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from binary import LOW, HIGH, classes, temperature
from switch import OPT

INK, STEEL = "#152F42", "#485F6E"
BLUE, TEAL = "#24578E", "#006B62"
PALE, MINT = "#E8F0F9", "#E1F2ED"


def observations(data):
    """Three consecutive readings from the same run as the trajectory figure."""
    with np.load(data/"binary.npz") as z:
        j = slice(11,14)
        bits = z["gradual_7_bits"][j].astype(int)
        a = z["gradual_7_A"][j,-1]
        t = z["gradual_7_T"][j,-1]
    level = np.where(bits, HIGH, LOW)
    fixed = temperature(OPT,level)
    assert np.array_equal(bits, [1,0,1])
    assert np.array_equal(bits, (a>OPT).astype(int))
    assert np.all(classes(t)==1) and np.array_equal(classes(fixed),2*bits)
    np.testing.assert_allclose(temperature(a,level),t,rtol=0,atol=1.e-10)
    return bits, level, fixed, a, t


def diagram(data):
    observations(data)  # Check the three readings quoted in the article.
    f = plt.figure(figsize=(6.3,1.52))
    g = f.add_axes([0,0,1,1])
    g.set(xlim=(0,630),ylim=(181,29),xticks=[],yticks=[])
    g.set_axis_off()

    def label(x,y,s,size=9.6,color=INK,bold=False,align="center"):
        g.text(x,y,s,ha=align,va="center",fontsize=size,color=color,
               weight="bold" if bold else "normal")

    def box(x,y,w,h,fc,ec="none",r=5):
        g.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
                                   facecolor=fc,edgecolor=ec,lw=.8))

    def arrow(x0,y0,x1,y1,color):
        g.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle="-|>",mutation_scale=12,
                                    linewidth=1.6,color=color,shrinkA=0,shrinkB=0))

    box(4,38,217,134,PALE,"#C0D4E8")
    box(409,38,217,134,MINT,"#B2D8CE")
    label(112,56,r"World of the surface  $W$",9.7,BLUE,True)
    label(112,84,r"Stellar irradiance  $SL_t$")
    label(112,106,"Radiative equilibrium")
    label(112,142,r"$\sigma T_t^4 = SL_t(1-A_t)$",11.4,BLUE)
    label(517,56,r"Living surface  $R$",11,TEAL,True)
    label(517,84,"Daisies compete for sites")
    label(517,106,r"Growth depends on $T_i$")
    label(517,142,r"Replacement sets $A_{t+1}$",9.6,TEAL,True)
    label(315,46,"Action",8.8,STEEL)
    label(315,66,r"Albedo  $A_t$",9.7,TEAL,True)
    arrow(406,82,224,82,TEAL)
    label(315,115,"Feedback",8.8,STEEL)
    label(315,135,r"Temperature  $T_t$",9.2,BLUE,True)
    arrow(224,152,406,152,BLUE)
    return f
