"""Generate the seven publication figures and an overview sheet."""
from PIL import Image,ImageDraw,ImageFont
import matplotlib
from design import ROOT
from mechanisms import attacks,architecture
from results import confound,banks,recall,tracks,prefixes


def contact():
    font=ImageFont.truetype(matplotlib.get_data_path()+'/fonts/ttf/DejaVuSans-Bold.ttf',26)
    sheet=Image.new('RGB',(2200,2210),'#E5E7EB')
    draw=ImageDraw.Draw(sheet)
    panels=[(30,26,727,588),(780,26,1380,588),(30,644,1055,432),(1115,644,1055,432),
            (30,1106,1055,410),(1115,1106,1055,410),(30,1546,2140,633)]
    titles=['Attack mechanisms','Architecture and scores','Sequence length','Reference banks','DoSRandom operating points','Ghost and genuine tracks','Controlled window caps']
    for index,(file,box,title) in enumerate(zip(sorted((ROOT/'png').glob('0*.png')),panels,titles),1):
        x,y,w,h=box
        im=Image.open(file).convert('RGB')
        im.thumbnail((w-50,h-86),Image.Resampling.LANCZOS)
        draw.rectangle((x,y,x+w,y+h),fill='white')
        draw.text((x+22,y+14),f'{index:02}   {title}',font=font,fill='#172B4D')
        sheet.paste(im,(x+(w-im.width)//2,y+55+(h-58-im.height)//2))
    sheet.save(ROOT/'contact-sheet.png')


if __name__=='__main__':
    for draw in [attacks,architecture,confound,banks,recall,tracks,prefixes]:
        draw()
    contact()
