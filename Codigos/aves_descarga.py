import requests
import os

API_KEY = "91e7862e56fb2d555c543402eeed4b7243c8d5f3"  # Reemplaza con tu clave si es necesario
BASE_URL = "https://xeno-canto.org/api/3/recordings"
PER_PAGE = 100

# Carpeta base donde guardar los audios
BASE_FOLDER = r"D:\XENO_CANTO AUDIOS GUASCA\Audios"
os.makedirs(BASE_FOLDER, exist_ok=True)

def descargar_audios(especies):
    for especie in especies:
        especie_folder = os.path.join(BASE_FOLDER, especie.replace(" ", "_"))
        os.makedirs(especie_folder, exist_ok=True)
        
        print(f"\nIniciando descarga para: {especie}")
        page = 1
        total_pages = 1
        
        while page <= total_pages:
            print(f"Descargando página {page} de {total_pages} para {especie}...")
            
            params = {
                "query": f'sp:\"{especie}\"',
                "key": API_KEY,
                "per_page": PER_PAGE,
                "page": page
            }

            try:
                response = requests.get(BASE_URL, params=params, timeout=15)
                response.raise_for_status()
                data = response.json()
            except requests.RequestException as e:
                print(f"⚠️ Error al obtener datos de {especie} en la página {page}: {e}")
                break  # pasa a la siguiente especie si hay error con la API
            except ValueError:
                print(f"⚠️ Error al decodificar JSON para {especie} en la página {page}.")
                break

            total_pages = data.get('numPages', 1)

            for recording in data.get('recordings', []):
                file_field = recording.get('file', '')
                file_name = recording.get('file-name', 'audio_desconocido.mp3')

                # Validar la URL del archivo
                if file_field.startswith("http"):
                    file_url = file_field
                else:
                    file_url = f"https://xeno-canto.org{file_field}"
                
                print(f"Descargando {file_name} desde {file_url}...")

                try:
                    audio_response = requests.get(file_url, timeout=30)
                    audio_response.raise_for_status()
                    with open(os.path.join(especie_folder, file_name), 'wb') as f:
                        f.write(audio_response.content)
                except requests.RequestException as e:
                    print(f"❌ Error al descargar {file_name}: {e}")
                except OSError as e:
                    print(f"❌ Error al guardar {file_name}: {e}")

            page += 1

    print("\n✅ ¡Descarga completa para todas las especies!")

# Ejemplo de uso:
lista_especies = [
    'Sturnella magna',
    'Pyrrhura calliptera',
    'Rallus semiplumbeus',
    'Gallinago nobilis',
    'Eriocnemis cupreoventris',
    'Contopus cooperi',
    'Ara ararauna',
    'Sericossypha albocristata'
]

descargar_audios(lista_especies)
