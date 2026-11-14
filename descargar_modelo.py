from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "Isaias123123123123/rul-lab-fd001-v2"
NOMBRE_MODELO = "modelo_rul_fd001_v2.pkl"

def asegurar_modelo_v2():
    carpeta = Path(__file__).resolve().parent / "modelos"
    carpeta.mkdir(parents=True, exist_ok=True)
    modelo = carpeta / NOMBRE_MODELO

    if not modelo.is_file():
        hf_hub_download(
            repo_id=REPO_ID,
            filename=NOMBRE_MODELO,
            local_dir=str(carpeta),
        )

    return modelo
