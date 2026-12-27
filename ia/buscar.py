import sys
from pathlib import Path
from sentence_transformers import SentenceTransformer, util
from PIL import Image

model = SentenceTransformer("clip-ViT-B-32")

def cargar(ruta):
    return Image.open(ruta).convert("RGB")

consulta = Path(sys.argv[1])
emb_consulta = model.encode(cargar(consulta))

resultados = []
for ruta in Path("fotos").glob("*.jpg"):
    if ruta.name == consulta.name:
        continue
    emb = model.encode(cargar(ruta))
    similitud = util.cos_sim(emb_consulta, emb).item()
    resultados.append((similitud, ruta.name))

resultados.sort(reverse=True)
for similitud, nombre in resultados:
    print(f"{similitud:.3f} {nombre}")