from sentence_transformers import SentenceTransformer, util
from PIL import Image

#Carga el modelo ClIP
model = SentenceTransformer("clip-ViT-B-32")

def cargar(ruta):
    return Image.open(ruta).convert("RGB")

#convierte cada foto en un embedding (una lista de 512 númmeros)
emb_a = model.encode(cargar("fotos/perro_1.jpg"))
emb_b = model.encode(cargar("fotos/gato_1.jpg"))

#calcula la similitud entre las dos fotos
similitud = util.cos_sim(emb_a, emb_b).item()
print("Foto A:", "fotos/perro_1.jpg")
print("Foto B:", "fotos/gato_1.jpg")
print(f"similitud: {similitud:.3f}")
