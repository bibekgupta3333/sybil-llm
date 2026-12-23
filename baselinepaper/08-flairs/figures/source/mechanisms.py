"""Schematic illustrations, drawn as vector primitives. No empirical positions."""
from design import (Plate,SINGLE,DOUBLE,BLUE,NAVY,MUTED,TEAL,RED,PURPLE,ORANGE,
                    PAD,BG,WHITE,RULE,DARK_TEAL,OCHRE,Polygon,np)


def vehicle(p,x,y,paint,ghost=False):
    """Roof, windshields and wheels distinguish vehicles from message arrows."""
    if ghost:
        p.rect(x-6.2,y-3.3,12.4,6.6,'#FFF7E3',OCHRE,.85,linestyle=(0,(2,1)),zorder=5)
        p.rect(x-3.5,y-1.9,6,3.8,'#FFDA83',zorder=6)
        return
    for side in (-3.5,2.4):
        for axle in (-4.6,2.4):
            p.rect(x+axle,y+side,2.4,1.1,NAVY,zorder=4)
    outline=[(-6,-2.5),(-4,-3.2),(3.6,-3.2),(6,-2.3),(6,2.3),(3.6,3.2),(-4,3.2),(-6,2.5)]
    p.a.add_patch(Polygon([(x+u,y+v) for u,v in outline],fc=paint,ec=NAVY,lw=.45,zorder=5))
    for k in (-3.9,1.4):
        p.rect(x+k,y-2.2,1.7,4.4,WHITE,zorder=6)
    if paint==RED:
        p.line(x-1.7,y-2,x+.9,y+2,NAVY,.85,z=7)


def attacks():
    p=Plate(SINGLE,160)
    for i,title in enumerate(['GridSybil','DataReplaySybil','DoSRandomSybil','DoSDisruptiveSybil']):
        x=1+121*(i%2)
        y=1+66*(i//2)
        p.panel(x,y+5,'ABCD'[i],title)
        p.rect(x,y+13,114,49,BG)
        for v in (13,62):
            p.line(x,y+v,x+114,y+v,RULE)
        for v in (29,46):
            p.line(x,y+v,x+114,y+v,'#CCD5DF',.55,(0,(6,3)))
        def car(a,b,c): vehicle(p,x+a,y+b,c)
        def fake(a,b): vehicle(p,x+a,y+b,ORANGE,True)
        def arrow(a,b,c,d,color=RED,bend=0):p.arrow(x+a,y+b,x+c,y+d,color,.8,bend=bend)
        def path(a,b,c,d,virtual=False):
            p.line(x+a,y+b,x+c,y+d,OCHRE if virtual else MUTED,.85,(0,(2,1.7)) if virtual else '-')
        def label(a,b,s):p.text(x+a,y+b,s,8,color=NAVY)
        for a,b,k in [(101,54,BLUE),(38,54,RED),(98,21,TEAL)]:
            path(a-24,b,a-6,b)
            car(a,b,k)
        if i==0:
            for a,b,t in [(29,21,'P1'),(64,21,'P2'),(29,37,'P3'),(64,37,'P4')]:
                path(a-12,b,a-6,b,True)
                fake(a,b)
                label(a-26,b,t)
            arrow(45,54,93,54)
        elif i==1:
            path(30,21,76,21)
            p.mark(x+31,y+21,'o',WHITE,4,DARK_TEAL)
            label(2,21,'Past')
            arrow(32,24,38,49,MUTED,-.16)
            path(45,38,65,38,True)
            fake(70,38)
            label(80,38,'P1')
            arrow(45,54,93,54)
        else:
            if i==2:
                for a,b,t in [(20,37,'P1'),(42,21,'P2'),(73,39,'P3')]:
                    fake(a,b)
                    label(a-20,b,t)
                path(24,33,37,25,True)
                path(48,24,66,35,True)
            else:
                path(10,21,80,21)
                for a,t in [(20,'P1'),(48,'P2'),(76,'P3')]:
                    p.mark(x+a,y+21,'o',WHITE,3.4,DARK_TEAL)
                    path(a,24,a,30,True)
                    fake(a,34)
                    label(a-7,42,t)
            for offset in [-3,0,3]:
                arrow(45,54+offset,93,54+offset)
    for a,label,c in [(8,'Receiver',BLUE),(66,'Benign',TEAL),(117,'Attacker',RED),(174,'Ghost',ORANGE)]:
        vehicle(p,a,138,c,c==ORANGE)
        p.text(a+9,138,label,8)
    p.line(2,153,15,153,MUTED,.9)
    p.text(18,153,'Genuine',8)
    p.line(65,153,78,153,OCHRE,.9,(0,(2,1.7)))
    p.text(81,153,'Fabricated',8)
    p.arrow(137,153,152,153,RED)
    p.text(156,153,'Transmission',8)
    p.save('01_attacks')


def matrix(p,x,y,masked=False):
    for i in range(7):
        for j in range(13):
            shade=PAD if i>=5 else ('#BADAEA' if (i+3*j)%4 else '#7AB6D7')
            hidden=masked and (i,j) in [(0,0),(0,5),(0,10),(1,1),(1,8),(2,5),(2,6),(2,12),(3,2),(3,9),(4,1),(4,7),(4,11)]
            p.rect(x+j*2.8,y+i*2.8,2.52,2.52,PURPLE if hidden else shade)
            if hidden:
                p.line(x+j*2.8,y+i*2.8+2.4,x+j*2.8+2.4,y+i*2.8,NAVY,.45)
        p.rect(x+38,y+i*2.8,2.6,2.52,NAVY if i<5 else PAD)


def architecture():
    p=Plate(DOUBLE,185)
    p.rect(.5,.5,495.5,33,BG)
    p.text(5,9,'VeReMi-Extension',8.5,True)
    p.text(5,22,'20.36 M messages')
    p.arrow(90,16,104,16)
    p.text(110,9,'Sender-disjoint splits',8.4,True)
    p.text(110,22,'Period and vehicle')
    p.arrow(214,16,228,16)
    p.text(234,9,'Receiver links',8.4,True)
    p.text(234,22,'Pseudonym + true sender*')
    p.arrow(351,16,363,16)
    matrix(p,368,7)
    p.text(414,9,'T × 13 + mask',8.4,True)
    p.text(414,22,'Normalize, pad',8)
    p.text(2,43,'Model',8.4,True)
    p.text(86,43,'Training and representation',8.4,True)
    p.text(353,43,'Inference score',8.4,True)
    p.arrow(331,43,347,43)
    for y in (50,81,110,142,161):
        p.line(1,y,496,y,RULE,.55)
    p.text(2,59,'ConvAE',8.4,True)
    p.text(2,72,'14 × T input')
    for i,h in enumerate([15,11,7,7,11,15]):
        x=87+14*i+(12 if i>2 else 0)
        for j in range(3):
            p.rect(x+j*1.5,64-h/2-j,7,h,'#B8DBED' if i<3 else '#BAE5D9',NAVY,.45,zorder=4+j)
    p.rect(129,59,5,8,NAVY)
    p.text(135,75,'16-D latent',8,ha='center')
    p.text(190,59,'Conv1D   14 → 32 → 64 → 64   (k = 3)',8)
    p.text(190,72,'Transposed conv. → 13 × T',8)
    p.text(353,59,'MSE or Mahalanobis',8.2,True)
    p.text(353,72,'Supervised head → probability',8)
    p.text(2,90,'Masked AE',8.4,True)
    p.text(2,102,'20% masking')
    matrix(p,87,86,True)
    p.arrow(133,95,146,95)
    p.text(151,90,'TabMLP or TabResNet',8.2,True)
    p.text(151,102,'Flattened input → mirrored decoder',8)
    p.text(353,90,'Masked reconstruction',8.2,True)
    p.text(353,102,'Five held-out cell groups',8)
    p.text(2,120,'TimesNet',8.4,True)
    p.text(2,133,'T = 32 only')
    for i in range(4):
        p.rect(87+i*8,116,5.6,17,'#ACDBCE',DARK_TEAL,.55)
        for k in range(3):
            p.line(88+i*8,120+k*4,91.5+i*8,120+k*4,DARK_TEAL,.7)
    p.text(123,120,'4 TimesBlocks · width 128 · FF 64',8.1,True)
    p.text(123,133,'Masked, physics and contrastive losses',8)
    p.arrow(284,125,295,125)
    p.text(319,120,'Pool',8.2,True,ha='center')
    p.text(319,133,'128-D',8,ha='center')
    for x,y in [(355,119),(361,115),(368,125),(359,127),(372,116),(377,131),(357,136),(370,136),(377,121)]:
        p.mark(x,y,'o',BLUE,2)
    p.mark(364,122,'*',RED,5)
    p.text(383,117,'Cosine kNN-5',8.1,True)
    p.text(383,127,'Bank: 200,000',8)
    p.text(383,137,'Also Mahalanobis + MSE',8)
    p.text(2,151,'Baselines',8.4,True)
    p.text(86,151,'Length, F2MD, kinematic residual, raw kNN-5 and Isolation Forest')
    p.rect(.5,163,495.5,21,'#E9F4F4')
    p.text(5,173.5,'Test windows',8.2,True)
    p.arrow(73,173.5,88,173.5)
    p.text(94,173.5,'Raw and matched AUROC',8.1,True)
    p.text(225,173.5,'AP and recall at fixed FPR',8.1,True)
    p.text(358,173.5,'Ghost vs. genuine tracks',8.1,True)
    p.save('02_architecture')
