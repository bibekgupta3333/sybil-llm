"""Draw two column-width vector diagrams with ReportLab and Matplotlib."""

from pathlib import Path

import matplotlib
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

FONT_DIR = Path(matplotlib.get_data_path()) / 'fonts/ttf'
for family, suffix in [('Normal', ''), ('Bold', '-Bold')]:
    pdfmetrics.registerFont(TTFont(family, str(FONT_DIR / ('DejaVuSans' + suffix + '.ttf'))))

INK = '#192F42'
TEAL = '#006D70'
RULE = '#607785'
LIGHT = '#F0F4F6'
WHITE = '#FFFFFF'
WIDTH = 238.5


class Diagram:
    """Use points and top-down coordinates to match the two-column paper."""

    def __init__(self, name, height):
        self.height = height
        path = Path(__file__).resolve().parent / (name + '.pdf')
        self.c = Canvas(str(path), pagesize=(WIDTH, height), invariant=1, initialFontName='Normal')
        self.c.setAuthor('')
        self.c.setTitle(name.replace('_', ' ').title())
        self.c.setLineJoin(1)

    def label(self, x, y, s, size=8, bold=False, color=INK, align='center'):
        font = 'Bold' if bold else 'Normal'
        self.c.setFont(font, size)
        self.c.setFillColor(HexColor(color))
        draw = {'center': self.c.drawCentredString, 'left': self.c.drawString, 'right': self.c.drawRightString}
        draw[align](x, self.height - y, s)

    def line(self, x, y, x2, y2, color=RULE, width=.65):
        self.c.setLineWidth(width)
        self.c.setStrokeColor(HexColor(color))
        self.c.line(x, self.height - y, x2, self.height - y2)

    def arrow(self, x, y, down=False):
        path = self.c.beginPath()
        path.moveTo(x, self.height - y)
        for a in (-1.85, 1.85):
            dx, dy = (a, -3.8) if down else (-3.8, a)
            path.lineTo(x + dx, self.height - y - dy)
        path.close()
        self.c.setFillColor(HexColor(RULE))
        self.c.drawPath(path, stroke=0, fill=1)

    def box(self, x, y, w, h, fill=WHITE):
        self.c.setFillColor(HexColor(fill))
        self.c.setStrokeColor(HexColor(RULE))
        self.c.setLineWidth(.55)
        self.c.rect(x, self.height - y - h, w, h, stroke=1, fill=1)

    def pipeline(self):
        centers = [36, WIDTH / 2, WIDTH - 36]
        for i, (title, detail) in enumerate([('Receiver logs', '8 scenarios'), ('Sender split', 'within period'),
                                              ('Link windows', '13 features')]):
            x = centers[i]
            self.box(x-35.5, 1, 71, 26, LIGHT)
            self.label(x, 11.6, title, 7.9, True)
            self.label(x, 21.4, detail, 7.6)
            if i:
                self.line(x-47.5, 14, x-38.5, 14)
                self.arrow(x-35.7, 14)
        self.line(centers[2], 27, centers[2], 34)
        self.line(centers[0], 34, centers[2], 34)
        for x, (title, detail) in zip(centers, [('Controls', 'Length, F2MD'), ('Autoencoders', 'Error, head'),
                                                ('TimesNet', 'kNN distance')]):
            self.line(x, 34, x, 39)
            self.arrow(x, 42, True)
            self.box(x-35.5, 42, 71, 26)
            self.label(x, 52.6, title, 7.85, True, TEAL)
            self.label(x, 62.5, detail, 7.6)
            self.line(x, 68, x, 74)
        self.line(centers[0], 74, centers[2], 74)
        self.line(centers[1], 74, centers[1], 78)
        self.arrow(centers[1], 81, True)
        self.box(.5, 81, WIDTH-1, 17, LIGHT)
        self.label(119.25, 92.2, 'Raw and matched AUROC   ·   Recall at fixed FPR', 8, True)
        self.c.save()

    def tracks(self):
        """Schematic paths only. The two numbers are the pretrained kNN-5 row."""
        self.label(2, 8, 'Claimed positions over time', 8, True, align='left')
        self.label(203, 8, 'AUROC', 8, True)
        self.line(1, 12, 237, 12, width=.55)
        self.line(167, 16, 167, 83, width=.5)
        for ghost, y, title, auc in [(False, 41, 'Genuine track', '0.571'), (True, 76, 'Fabricated ghost', '0.964')]:
            color = TEAL if ghost else INK
            self.label(3, y-16, title, 8.1, True, color, 'left')
            self.label(203, y-5, auc, 13, True, color)
            self.c.setStrokeColor(HexColor(color))
            self.c.setLineWidth(1.25)
            self.c.setDash([4, 2.3] if ghost else [])
            points = [(6+t*141, y+20*t-39*t*t+6*t**3) for t in (0,.2,.4,.6,.8,1)]
            self.c.bezier(6, self.height-y, 53, self.height-y-20/3, 100, self.height-y-1/3,
                          147, self.height-y+13)
            self.c.setDash([])
            self.c.setFillColor(HexColor(WHITE if ghost else INK))
            for x, v in points:
                if ghost:
                    self.c.rect(x-2.15, self.height-v-2.15, 4.3, 4.3, fill=1)
                else:
                    self.c.circle(x, self.height-v, 2, fill=1)
        self.c.save()


if __name__ == '__main__':
    Diagram('evaluation_pipeline', 99).pipeline()
    Diagram('gridsybil_tracks', 84).tracks()
