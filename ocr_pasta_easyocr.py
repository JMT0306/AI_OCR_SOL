

from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from pdf2image import convert_from_path
import easyocr

POPPLER_PATH = r"C:\poppler\Library\bin"
DPI = 300

GRID_ROWS = 3
GRID_COLS = 2
OVERLAP = 0.08

reader = easyocr.Reader(["pt","en"], gpu=False)

INPUT_DIR = Path("entrada")


def load_images(path):

    if path.suffix.lower() == ".pdf":

        return convert_from_path(
            str(path),
            dpi=DPI,
            poppler_path=POPPLER_PATH
        )

    else:

        return [Image.open(path)]


def split_tiles(img):

    img = ImageOps.exif_transpose(img).convert("RGB")

    w,h = img.size

    tw = w/GRID_COLS
    th = h/GRID_ROWS

    ox = int(tw*OVERLAP)
    oy = int(th*OVERLAP)

    tiles=[]

    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):

            x0=max(0,int(c*tw)-ox)
            y0=max(0,int(r*th)-oy)
            x1=min(w,int((c+1)*tw)+ox)
            y1=min(h,int((r+1)*th)+oy)

            tiles.append(img.crop((x0,y0,x1,y1)))

    return tiles


def ocr(tile):

    arr=np.array(tile)

    return reader.readtext(arr,detail=0)


# MAIN
files=list(INPUT_DIR.glob("*"))

for file in files:

    print("\n==========================")
    print("FICHEIRO:",file.name)

    images=load_images(file)

    for i,img in enumerate(images):

        print("\n--- PAGINA",i+1,"---")

        tiles=split_tiles(img)

        for t in tiles:

            lines=ocr(t)

            for line in lines:

                print(line)
