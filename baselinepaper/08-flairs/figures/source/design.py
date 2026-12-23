"""Shared vector primitives in physical points, with the origin at top left."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, FancyArrowPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAVY, BLUE, TEAL, ORANGE, RED, PURPLE, PAD = (
    '#172B4D','#0072B2','#009E73','#E69F00','#D55E00','#9B72B0','#E5E7EB')
MUTED, RULE, BG, WHITE = '#455973','#A9B6C6','#F4F7FA','#FFFFFF'
DARK_TEAL, OCHRE = '#006951','#965000'
DOUBLE, SINGLE = 496.8, 237.6
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'pdf.fonttype':42,
                     'svg.fonttype':'none','svg.hashsalt':'vehicle','axes.unicode_minus':True,
                     'lines.solid_capstyle':'round','text.color':NAVY,'axes.labelcolor':NAVY,
                     'xtick.color':NAVY,'ytick.color':NAVY,'axes.edgecolor':MUTED})


def data(name):
    return pd.read_csv(ROOT/'data'/f'{name}.csv')


class Plate:
    """Compose charts at print size. Text remains editable in SVG."""
    def __init__(self,w,h):
        self.w,self.h=w,h
        self.f=plt.figure(figsize=(w/72,h/72),dpi=144)
        self.a=self.f.add_axes([0,0,1,1],xlim=(0,w),ylim=(h,0))
        self.a.axis('off')
        self.texts=[]

    def text(self,x,y,s,size=8.2,bold=False,color=NAVY,ha='left',**kw):
        assert size>=8
        artist=self.a.text(x,y,s,fontsize=size,weight='bold' if bold else 'normal',
                           color=color,ha=ha,va='center',zorder=9,**kw)
        self.texts.append(artist)

    def panel(self,x,y,letter,title):
        self.text(x,y,letter,9.2,True,BLUE)
        self.text(x+12,y,title,8.5,True)

    def line(self,x,y,u,v,c=RULE,lw=.65,ls='-',z=2):
        self.a.plot([x,u],[y,v],color=c,lw=lw,ls=ls,zorder=z)

    def arrow(self,x,y,u,v,c=MUTED,lw=.85,ls='-',bend=0):
        self.a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7,
                         shrinkA=0,shrinkB=0,color=c,lw=lw,linestyle=ls,zorder=3,
                         connectionstyle=f'arc3,rad={bend}'))

    def rect(self,x,y,w,h,fill=WHITE,edge='none',lw=.55,**kw):
        self.a.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,lw=lw,**kw))

    def mark(self,x,y,style='o',color=BLUE,size=4.6,edge=None):
        self.a.plot(x,y,marker=style,ms=size,mec=edge or color,mfc=color,mew=.8,ls='',zorder=6)

    def save(self,name):
        self.f.canvas.draw()
        renderer=self.f.canvas.get_renderer()
        boxes=[t.get_window_extent(renderer) for t in self.texts]
        for i,b in enumerate(boxes):
            if b.x0<-.5 or b.y0<-.5 or b.x1>self.w*2+.5 or b.y1>self.h*2+.5:
                raise ValueError((name,'outside',self.texts[i].get_text(),b))
            for j in range(i):
                if b.shrunk(.99,.82).overlaps(boxes[j].shrunk(.99,.82)):
                    raise ValueError((name,'overlap',self.texts[i].get_text(),self.texts[j].get_text()))
        for ext in ('pdf','svg','png'):
            dest=ROOT/ext/f'{name}.{ext}'
            dest.parent.mkdir(exist_ok=True)
            meta={'Creator':'Matplotlib','CreationDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else None
            self.f.savefig(dest,dpi=600,metadata=meta,facecolor='white')
        plt.close(self.f)
