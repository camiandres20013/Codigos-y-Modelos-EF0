import os
import re

ruta = r"D:\XENO_CANTO AUDIOS GUASCA\Imagenes\espectrogramas Ara_ararauna"

 filename = "".join(c for c in filename if c.isalnum() or c in ('','_','-')).rstrip()
    if len(filename) > 100:
        filename = filename[:100]
