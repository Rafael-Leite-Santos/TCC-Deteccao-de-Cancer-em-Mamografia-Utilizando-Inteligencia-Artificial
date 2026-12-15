"""png_para_dicom.py - converte o "PNG com camadas" da interface em DICOM para impressao.

Uso (na raiz do clone, venv ativo):
    python png_para_dicom.py <png_com_camadas> <dicom_original> [--cinza] [--saida arquivo.dcm]

- Gera um DICOM Secondary Capture (imagem derivada, caixas "queimadas" na imagem).
- Acrescenta uma faixa no topo com o aviso de prototipo academico (nao e diagnostico).
- Nao copia identificadores nem UIDs do exame original (PatientName/ID ficticios, UIDs novos),
  para o arquivo nunca se misturar com exames reais num PACS.
- Padrao: RGB (vermelho = modelo, verde tracejado = radiologistas).
- --cinza: para impressora so em tons de cinza. Vermelho vira PRETO (caixa do modelo e fundo
  do rotulo, texto continua branco) e verde vira BRANCO (tracejado dos radiologistas).
Do original so se leem lateralidade e incidencia (se existirem) e o tamanho, para conferir.
"""
import argparse
import os

import numpy as np
import pydicom
from PIL import Image, ImageDraw, ImageFont
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

AVISO = "PROTOTIPO ACADEMICO - NAO E DIAGNOSTICO - TCC Eng. Eletronica e Telecom. PUC Minas"


def fonte(tamanho):
    for nome in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            pass
    return ImageFont.load_default()


def para_cinza(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    cinza = (0.299 * r + 0.587 * g + 0.114 * b).round().astype(np.uint8)
    vermelho = (r > 150) & (r - g > 80) & (r - b > 80)
    verde = (g > 120) & (g - r > 60) & (g - b > 30)
    cinza[vermelho] = 0
    cinza[verde] = 255
    return cinza


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("png")
    ap.add_argument("dicom_original")
    ap.add_argument("--cinza", action="store_true")
    ap.add_argument("--saida")
    a = ap.parse_args()

    img = Image.open(a.png).convert("RGB")
    orig = pydicom.dcmread(a.dicom_original, stop_before_pixels=True)
    w, h = img.size
    if (int(orig.Columns), int(orig.Rows)) != (w, h):
        print(f"AVISO: PNG {w}x{h} difere do DICOM {orig.Columns}x{orig.Rows} (o PNG foi redimensionado?)")

    faixa = max(40, h // 45)
    novo = Image.new("RGB", (w, h + faixa), (0, 0, 0))
    novo.paste(img, (0, faixa))
    ImageDraw.Draw(novo).text((10, faixa // 5), AVISO, fill=(255, 255, 255), font=fonte(int(faixa * 0.55)))
    arr = np.asarray(novo)
    if a.cinza:
        arr = para_cinza(arr)

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    fm.MediaStorageSOPInstanceUID = generate_uid()
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = Dataset()
    ds.file_meta = fm
    ds.is_little_endian, ds.is_implicit_VR = True, False

    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = fm.MediaStorageSOPInstanceUID
    ds.StudyInstanceUID, ds.SeriesInstanceUID = generate_uid(), generate_uid()
    ds.PatientName, ds.PatientID = "TCC^DEMONSTRACAO", "TCC-DEMO"
    ds.Modality, ds.ConversionType = "OT", "WSD"
    ds.ImageType = ["DERIVED", "SECONDARY"]
    ds.BurnedInAnnotation = "YES"
    ds.SeriesDescription = "Deteccoes do modelo (prototipo academico)"
    ds.ImageComments = AVISO
    ds.SeriesNumber, ds.InstanceNumber = 999, 1
    for tag in ("ImageLaterality", "ViewPosition"):
        if tag in orig:
            setattr(ds, tag, orig.get(tag))

    ds.Rows, ds.Columns = arr.shape[0], arr.shape[1]
    ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
    if arr.ndim == 3:
        ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
    else:
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
    ds.PixelData = np.ascontiguousarray(arr).tobytes()

    saida = a.saida or os.path.splitext(a.png)[0] + ("_cinza" if a.cinza else "") + ".dcm"
    ds.save_as(saida, write_like_original=False)
    teste = pydicom.dcmread(saida)
    print(f"Gerado: {saida}  ({teste.Columns}x{teste.Rows}, {teste.PhotometricInterpretation})")


if __name__ == "__main__":
    main()
