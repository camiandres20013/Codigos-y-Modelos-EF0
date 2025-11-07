import librosa
import librosa.display
import numpy as np
import soundfile as sf
import os
import matplotlib.pyplot as plt
from PIL import Image
from scipy.signal import butter, filtfilt
import noisereduce as nr   # ← agregado

# ----------------- PARÁMETROS GLOBALES -----------------
SR = 32000
fragmento_duracion = 10     # segundos por fragmento
HPF = 1400                  # corte del filtro paso alto (Hz)
Mels = 128
FFT = 2048
ImgSize = 224
FFTLenght = 512
SNR_THRESHOLD = 5           # umbral mínimo de relación señal/ruido
# -------------------------------------------------------

# Carpeta principal con subcarpetas por especie
CARPETA_PRINCIPAL = r"D:\XENO_CANTO AUDIOS GUASCA\Audios"

# ----------------- FUNCIONES -----------------
def filtro_pasoalto(y, SR, cutoff=HPF):
    nyquist = 0.5 * SR
    corte_filtro = cutoff / nyquist
    b, a = butter(4, corte_filtro, btype='high', analog=False)
    return filtfilt(b, a, y)

def calcular_snr(y, FFT, FFTLenght, percentil_ruido=10):
    rms = librosa.feature.rms(y=y, frame_length=FFT, hop_length=FFTLenght)[0]
    ruido_percentil = np.percentile(rms, percentil_ruido)
    ruido_percentil = max(ruido_percentil, 1e-10)
    potencia_media = np.mean(rms**2)
    potencia_ruido = ruido_percentil**2
    snr_db = 10 * np.log10(potencia_media / potencia_ruido)
    return snr_db

def audio_espectograma(y, sr, filename, output_dir, index):
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=FFT, hop_length=FFTLenght,
        n_mels=Mels, fmin=HPF, fmax=sr//2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_normalizado = (mel_db - mel_db.min()) / (mel_db.max() - mel_db.min())

    plt.figure(figsize=(2.24, 2.24), dpi=100)
    plt.axis('off')
    librosa.display.specshow(mel_normalizado, sr=sr, hop_length=FFTLenght,
                             x_axis=None, y_axis=None, cmap='magma')

    os.makedirs(output_dir, exist_ok=True)
    temp_path = os.path.join(output_dir, f"{filename}_chunk{index}_temp.png")
    final_path = os.path.join(output_dir, f"{filename}_chunk{index}.png")

    plt.savefig(temp_path, bbox_inches='tight', pad_inches=0)
    plt.close()

    img = Image.open(temp_path).convert("RGB")
    img = img.resize((ImgSize, ImgSize), Image.BICUBIC)
    img.save(final_path)
    os.remove(temp_path)

def procesar_audio(filepath, output_dir, snr_threshold=SNR_THRESHOLD):
    filename = os.path.splitext(os.path.basename(filepath))[0]
    print(f"\n🎧 Procesando: {filename}")

    try:
        y, sr = librosa.load(filepath, sr=SR, mono=True)
    except Exception as e:
        print(f"❌ Error al cargar {filename}: {e}")
        return

    # --- 1️⃣ Filtro paso alto ---
    y = filtro_pasoalto(y, sr, cutoff=HPF)

    # --- 2️⃣ Reducción de ruido ---
    try:
        y = nr.reduce_noise(y=y, sr=sr)
        print("   🔇 Reducción de ruido aplicada.")
    except Exception as e:
        print(f"   ⚠️ Error al aplicar reducción de ruido: {e}")

    # --- 3️⃣ Fragmentación y procesamiento ---
    duracion_total = librosa.get_duration(y=y, sr=sr)
    samples_fragmento = int(fragmento_duracion * sr)

    for i, start in enumerate(range(0, len(y), samples_fragmento)):
        end = start + samples_fragmento
        chunk = y[start:end]
        if len(chunk) < samples_fragmento * 0.5:
            break
        snr = calcular_snr(chunk, FFT, FFTLenght)
        if snr < snr_threshold:
            print(f"   ⚠️ Descartado {filename}_chunk{i} (SNR={snr:.2f} dB)")
            continue

        audio_espectograma(chunk, sr, filename, output_dir, i)
        print(f"   ✅ Guardado: {filename}_chunk{i}.png")

# ----------------- PROCESAMIENTO DE CARPETAS -----------------
if __name__ == "__main__":
    print(f"📂 Buscando subcarpetas en: {CARPETA_PRINCIPAL}\n")

    especies = [d for d in os.listdir(CARPETA_PRINCIPAL) if os.path.isdir(os.path.join(CARPETA_PRINCIPAL, d))]
    if not especies:
        print("❌ No se encontraron subcarpetas de especies.")
    else:
        print(f"🔍 Se encontraron {len(especies)} especies: {especies}\n")

        for especie in especies:
            carpeta_especie = os.path.join(CARPETA_PRINCIPAL, especie)
            carpeta_salida = os.path.join(CARPETA_PRINCIPAL, "espectrogramas", especie)
            formatos = (".mp3", ".wav", ".flac", ".ogg", ".m4a")
            audios = [os.path.join(carpeta_especie, f) for f in os.listdir(carpeta_especie)
                      if f.lower().endswith(formatos)]

            if not audios:
                print(f"❌ No se encontraron audios para {especie}.")
                continue

            print(f"🔊 Procesando {len(audios)} audios de {especie}...\n")
            for audio in audios:
                procesar_audio(audio, output_dir=carpeta_salida)

        print("\n✅ Procesamiento completado.")
        print(f"📁 Imágenes guardadas en: {os.path.join(CARPETA_PRINCIPAL, 'espectrogramas')}")
