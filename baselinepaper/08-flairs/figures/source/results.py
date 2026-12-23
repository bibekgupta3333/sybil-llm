"""Plots from aggregate and per-seed CSVs. Coordinates in bank cartoons are illustrative."""

from design import (Plate,DOUBLE,BLUE,NAVY,MUTED,TEAL,RED,PURPLE,ORANGE,
                    BG,WHITE,RULE,DARK_TEAL,OCHRE,np,data)

ORDER=['DataReplay','DoSRandom','DoSDisruptive']


def confound():
    p=Plate(DOUBLE,141)
    p.panel(1,6,'A','Real messages per window')
    p.panel(219,6,'B','One-class ConvAE and length baseline')
    p.line(211,1,211,139)
    cdf=data('03_lengths')
    curves=[('Benign',BLUE,'o','-'),('GridSybil',DARK_TEAL,'s',(0,(4,1.5))),
            ('DataReplay',PURPLE,'^','-'),('DoSRandom',RED,'D','-'),
            ('DoSDisruptive',NAVY,'x',(0,(3,2)))]
    x=lambda n:28+(n-1)*5.54
    y=lambda q:112-94*q
    for k in np.arange(0,1.01,.25):
        p.line(28,y(k),105 if k in (.25,.5) else 200,y(k),RULE,.4)
        p.text(24,y(k),f'{k:.0%}',8,ha='right')
    for n in [1,4,8,12,16,20,24,28,32]:
        p.text(x(n),120,str(n),8,ha='center')
    for i,(name,c,m,ls) in enumerate(curves):
        vals=cdf[cdf.population==name]
        p.a.step(x(vals.n),y(vals.ecdf),where='post',color=c,lw=1.25,linestyle=ls,zorder=3)
        for k in ([1,8,16,24,32] if i!=4 else [3,12,20,28]):
            p.mark(x(k),y(vals.ecdf.iloc[k-1]),m,c,3.3)
        yy=64+i*9.8
        p.line(113,yy,128,yy,c,1.1,ls)
        p.mark(120,yy,m,c,3.6)
        p.text(132,yy,name,8)
    p.text(113,134,'Message count  (T = 32)',8.3,ha='center')
    p.text(76,30,'DoS curves overlap',8,color=MUTED)
    p.arrow(119,25,119,19.8)
    cols=['length_only','raw','matched','matched_start']
    symbols=[('Length',MUTED,'s'),('Raw',BLUE,'o'),('Length matched',PURPLE,'^'),('Length × start',DARK_TEAL,'D')]
    for xx,(label,c,m) in zip([222,271,309,408],symbols):
        p.mark(xx,19,m,c,4.5)
        p.text(xx+6,19,label,8)
    vals=data('03_conditional').groupby('attack',sort=False)[cols].mean()
    xx=lambda a:289+(a-.35)/.65*172
    for v in [.4,.5,.6,.7,.8,.9,1.]:
        p.line(xx(v),27,xx(v),112,NAVY if v==.5 else RULE,.75 if v==.5 else .35,
               (0,(2,2)) if v==.5 else '-')
        p.text(xx(v),120,f'{v:.1f}',8,ha='center')
    for j,name in enumerate(ORDER):
        yy=40+29*j
        p.text(218,yy,name,8.1,True)
        if j:p.line(218,yy-14.5,496,yy-14.5,RULE,.45)
        for i,(col,(_,c,m)) in enumerate(zip(cols,symbols)):
            v=vals.loc[name,col]
            y0=yy+(i-1.5)*6.6
            p.line(xx(.5),y0,xx(v),y0,c,.8)
            p.mark(xx(v),y0,m,c,4.4)
        p.text(495,yy+7.8,f'{vals.loc[name,"matched_start"]:.3f}',8.4,True,DARK_TEAL,'right')
    p.text(375,134,'Window AUROC   (dashed line = chance)',8.2,ha='center')
    p.save('03_length')


def neighborhood(p,x,mixed):
    """Same hypothetical query, 30 reference positions. Replace three in Mix10."""
    q=np.array([x+57,58])
    base=np.array([(9,29),(13,43),(10,67),(18,81),(24,50),(21,37),(33,39),(40,26),(37,77),(33,55),
                   (57,30),(49,83),(43,33),(61,88),(68,34),(71,79),(84,63),(86,43),(104,37),(95,52),
                   (79,27),(89,84),(102,77),(98,67),(22,64),(62,25),(84,74),(77,49),(33,87),(105,23)])
    if mixed:
        base[-3:]=[(49,56),(61,48),(63,65)]
    base[:,0]+=x
    for i in np.argsort(np.linalg.norm(base-q,axis=1))[:5]:
        p.line(*q,*base[i],MUTED,.8,(0,(2,1.4)))
    for i,(u,v) in enumerate(base):
        attack=mixed and i>=27
        p.mark(u,v,'^' if attack else 'o',ORANGE if attack else BLUE,5 if attack else 3.5,
               OCHRE if attack else BLUE)
    p.mark(*q,'*',RED,8.5,RED)


def banks():
    p=Plate(DOUBLE,118)
    p.panel(1,6,'A','Benign bank')
    p.panel(120,6,'B','10% mixed bank')
    for x,mix in [(1,False),(120,True)]:
        p.rect(x,16,113,80,BG,RULE,.55)
        neighborhood(p,x,mix)
    for x,m,c,s in [(6,'o',BLUE,'Benign'),(55,'^',ORANGE,'Attack reference'),(146,'*',RED,'Attack query')]:
        p.mark(x,107,m,c,7 if m=='*' else 4.6,OCHRE if m=='^' else c)
        p.text(x+7,107,s,8.1)
    p.line(239,1,239,116)
    p.panel(246,6,'C','AUROC gain with a benign bank')
    positions=lambda v:315+v*118
    for x,label,marker,color in [(427,'Raw','o',TEAL),(457,'Matched','s',PURPLE)]:
        p.mark(x-6,19,marker,color,4,NAVY)
        p.text(x,19,label,8,True)
    for v in np.arange(0,.81,.2):
        x=positions(v)
        p.line(x,23,x,90,NAVY if v==0 else RULE,.6 if v==0 else .4)
        p.text(x,97,f'{v:.1f}',8,ha='center')
    for i,r in enumerate(data('04_banks').itertuples()):
        y=32+i*17
        p.text(246,y,r.attack,8.05)
        a,b=positions(r.lo),positions(r.hi)
        p.line(a,y-3,b,y-3,NAVY,1.2)
        for xx in (a,b):p.line(xx,y-5.5,xx,y-.5,NAVY,.8)
        p.mark(positions(r.gain),y-3,'o',TEAL,3.2,NAVY)
        p.mark(positions(r.matched_gain),y+3,'s',PURPLE,3.6,NAVY)
        p.text(434,y,f'{r.gain:.3f}',8.1,ha='center')
        p.text(474,y,f'{r.matched_gain:.3f}',8.1,ha='center')
    p.text(370,111,'Benign minus mixed bank, fixed Mix10 encoder',8.1,ha='center')
    p.save('04_bank')


def recall():
    p=Plate(DOUBLE,144)
    vals=data('05_operating')
    p.rect(.5,15,496,32,'#EDF4F9')
    for j,(title,c,key) in enumerate([('Window AUROC',BLUE,'auroc'),('Recall at 1% FPR',DARK_TEAL,'recall')]):
        left=96+j*204
        p.panel(left,6,'AB'[j],title)
        for k in np.arange(0,1.01,.25):
            x=left+149*k
            p.line(x,15,x,111,RULE,.45)
            p.text(x,119,f'{k:g}',8,ha='center')
        for i,r in vals.iterrows():
            y=23+i*16
            if j==0:p.text(2,y,r.detector,8.4,i<2)
            p.rect(left,y-4,149*r[key],8,c)
            p.text(left+184,y,f'{r[key]:.3f}',8.4,i<2,ha='right')
    gap=100*(vals.recall[1]-vals.recall[0])
    p.text(248,136,f'Same AUROC to three decimals, {gap:.1f} percentage points apart in recall.',9,True,ha='center')
    p.save('05_recall')


def tracks():
    p=Plate(DOUBLE,124)
    df=data('06_tracks').groupby('detector').mean()
    for x,m,c,label in [(106,'s',NAVY,'Genuine track'),(193,'o',TEAL,'Ghost')]:
        p.mark(x,6,m,c,5)
        p.text(x+7,6,label,8.4)
    p.text(484,6,'Benign windows',8.1,True,ha='right')
    xx=lambda v:121+(v-.48)*511
    for v in [.5,.6,.7,.8,.9,1]:
        p.line(xx(v),15,xx(v),93,MUTED if v==.5 else RULE,.6,(0,(2,2)) if v==.5 else '-')
        p.text(xx(v),101,f'{v:.1f}',8,ha='center')
    p.line(1,36,495,36,RULE,.55,(0,(3,2)))
    for i,k in enumerate(['Supervised ConvAE','Clean TimesNet','Random TimesNet','Length']):
        y=[25,49,67,85][i]
        d=df.loc[k]
        p.text(2,y,k,8.3,True)
        a,b=xx(d.genuine),xx(d.ghost)
        p.line(a,y,b,y,MUTED,1)
        p.mark(a,y,'s',NAVY,4.6)
        p.mark(b,y,'o',TEAL,4.6,DARK_TEAL)
        p.rect(a-31,y-5,27,10,WHITE,zorder=4)
        p.rect(b+4,y-5,27,10,WHITE,zorder=4)
        p.text(a-5,y,f'{d.genuine:.3f}',8.2,ha='right')
        p.text(b+5,y,f'{d.ghost:.3f}',8.2,color=DARK_TEAL)
        p.text(467,y,f'{int(d.benign_n):,}',8.3,ha='center')
    p.text(250,116,'GridSybil window AUROC   (dashed vertical line = chance)',8.3,ha='center')
    p.save('06_tracks')


def prefixes():
    p=Plate(DOUBLE,148)
    d=data('07_prefixes')
    positions=[61,138,215,292,369,446]
    y=lambda v:119-(v-.63)*558
    for val in [.64,.68,.72,.76,.80]:
        p.text(31,y(val),f'{val:.2f}',8.2,ha='right')
        p.line(36,y(val),489,y(val),RULE,.45)
    for i,(k,c,m) in enumerate([('Original windows',BLUE,'o'),('Fixed prefixes',DARK_TEAL,'s')]):
        x=44+132*i
        p.mark(x,6,m,c,5)
        p.text(x+8,6,k,8.3,True)
        for u,t in zip(positions,[5,10,20,32,48,64]):
            if not i:p.text(u,125,str(t),8.3,ha='center')
            a=d[(d.cap==t)&(d.design==k)].auroc
            mid=u+(-9 if i==0 else 9)
            for xpos,v in zip(np.linspace(mid-5,mid+5,len(a)),a):
                p.mark(xpos,y(v),m,WHITE,3.1,c)
            p.line(mid-7,y(a.mean()),mid+7,y(a.mean()),c,1.7)
    p.text(487,6,'Points = seeds    Bars = means',8.2,ha='right')
    p.text(256,140,'Message cap T',8.5,True,ha='center')
    p.text(8,69,'AUROC',8.3,True,ha='center',rotation=90)
    p.save('07_prefixes')
