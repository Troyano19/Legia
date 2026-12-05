# LEGIA — banco de pruebas v3 (castellano ↔ leonés, El Prencipicu)

Evalúa los mismos modelos y con las mismas condiciones que el banco v2, ahora con **referencias en leonés**
(pares 1-1 de *El Prencipicu*) y con una **ablación del RAG por fuente**. El banco **solo mide y registra**: no descarta
modelos, no aplica límites de tiempo y no elige configuraciones.

## Qué cambia respecto al v2

| | v2 | v3 |
|---|---|---|
| Datos | FLORES+ (referencias asturianas) | **El Prencipicu** (referencias leonesas): 5 validación · 30 criba (fase 1) · resto evaluación (fase 2) |
| RAG | un léxico (leonés + asturiano) | **4 configuraciones por modelo**: sin RAG · `pallabreiru` · `alderique` · `ambas` (cada brazo con su base, solo sus fuentes) |
| Prompt | plantillas distintas con y sin RAG | **una sola plantilla**; con RAG solo se añade el bloque `<referencia>` |
| Claves de API | una por proveedor | **varias** (`GEMINI_API_KEYS`, `GROQ_API_KEYS`): se reparten y, al agotarse una, se sigue con las demás |
| Ejecuciones | local 3 · API 1 | **local 1** (deterministas, sin ±) · **API 3** en todas las fases (estabilidad) |
| Estadística | bootstrap pareado | bootstrap pareado **+ aleatorización aproximada**, IC 95 %, Holm; p-valores en las tablas |
| Informe | tablas | tablas + **gráficos** (`figures/`) + `summary.csv` + `comparisons.csv` |
| Umbrales | `thresholds` | eliminados (las decisiones las tomas tú con los datos) |
| Razonamiento | desactivado o al mínimo | **activado** con el nivel por defecto de cada modelo; `max_new_tokens` 512 → 4096 (igual para todos) |

No cambia: modelos, pesos (float32), temperatura 0, semilla, haces de los
traductores, recuperador léxico (búsqueda exacta + lematización), métricas (chrF++, BLEU, TER, COMET opcional).

## 1. Preparación (una vez)

1. Docker, llama.cpp y `.wslconfig`: igual que en v2 (ver apartado 6).
2. Copia tus ficheros (no van en el zip):
   - `data/prencipicu_pares.jsonl` (los 1180 pares 1-1)
   - `data/fuentes/diccionario_leones_completo.json` (L'Alderique) y `data/fuentes/pallabreiru_leones.json`
3. `.env` a partir de `.env.example`: `HF_TOKEN` y las listas de claves separadas por comas.
4. Construye y prepara:
   ```
   docker compose build bench
   docker compose run --rm bench prepare-data      # baraja con la semilla y crea validation / screening / evaluation
   docker compose run --rm bench rag-setup         # léxico y base de cada brazo + data/rag/setup_report.json
   docker compose run --rm bench show-arms
   docker compose run --rm bench keys --check      # cuántas claves hay y si responden (no las imprime)
   docker compose run --rm bench prepare-gguf --group gpu
   ```
   `prepare-data` elimina los pares duplicados exactos (frases repetidas en el libro) y lo anota en `data/splits/manifest.json`.
   `rag-setup` descarta las palabras gramaticales (`configs/palabras_gramaticales_es.txt`) y cualquier entrada larga que
   coincida con una oración de los conjuntos (filtro anti-fuga); los recuentos por fuente quedan en `setup_report.json`.

Comprueba qué recibe un modelo: `bench show-prompt --direction es2leon --text "..." --arm ambas`.

## 2. Ejecución

Cada modelo se **carga una vez** y se ejecuta con todas las configuraciones de RAG (`--arms all` = sin RAG + los tres brazos).
Todo es reanudable: repite el mismo comando.

```
# Fase 1 (criba, 30 oraciones)
docker compose run -d bench python scripts/orchestrate.py --phase screening --lanes api      # APIs, en segundo plano
.\scripts\run_gpu.ps1 -Phase screening                                                       # GPU (Linux: ./scripts/run_gpu.sh screening)
docker compose run --rm bench python scripts/orchestrate.py --phase screening --lanes cpu    # NLLB, M2M (solo sin RAG)

# Fase 2 (evaluación): lo mismo con evaluation
# Latencia interactiva (lote 1, sin concurrencia; con el equipo sin otra carga): lo mismo con latency
```
Opciones: `--arms none ambas` (solo algunas configuraciones), `--models ...`, `--limit 20`, `--runs N`.
En el portátil, los carriles GPU y CPU **uno detrás de otro**; el de API puede ir a la vez.

### APIs: claves, ritmo y cuota
- `rpm` y `tpm` de `configs/models.yaml` son **por clave**. Con `api.key_strategy: parallel` (por defecto) las peticiones se
  reparten entre todas las claves vivas, cada una a su ritmo: N claves ≈ N veces más rápido. Con `sequential` se usa una
  clave hasta agotarla y luego la siguiente.
- Cuando una clave devuelve 429 por **cuota diaria** (o es rechazada) se retira y el trabajo sigue con las demás. Si se
  agotan todas, el modelo se detiene **sin anotar errores**; al relanzar continúa donde iba.
- Las 3 ejecuciones, las dos direcciones y las 4 configuraciones van a **una sola cola concurrente**, ordenada para completar
  primero la ejecución 1 de todo (si la cuota no alcanza, lo ya hecho es un resultado completo). La recuperación del RAG se
  calcula una vez por oración y se reutiliza.
- Volumen por modelo de API en la fase 2: 1131 oraciones × 2 direcciones × 4 configuraciones × 3 ejecuciones ≈ **27 100
  peticiones**. Revisa la cuota diaria de cada clave antes de lanzar (`--arms`, `--runs` y `--limit` permiten trocearlo).
- **Claves de pago**: añade sus límites detrás de la clave en `.env` (`clave|rpm=1000|tpm=0`, ver `.env.example`). El banco
  ajusta la concurrencia de esa clave (rpm/15, máximo 128) y le envía casi todo el tráfico; las gratuitas siguen ayudando a su ritmo.
  Para ir aún más rápido, lanza **cada modelo de API en su propio contenedor** (`--models gemini-3.1-flash-lite` y
  `--models gpt-oss-120b`, ambos con `-d`): los dos proveedores trabajan a la vez.
- Las claves no se escriben en los resultados (solo su posición, `key_idx`). Comprueba que las condiciones de uso de cada
  proveedor permiten usar varias claves.

## 3. Resultados

```
docker compose run --rm bench evaluate --phase screening     # metrics.json + report.md + summary.csv + comparisons.csv + figures/
docker compose run --rm bench evaluate --phase latency
docker compose run --rm bench evaluate --phase evaluation
docker compose run --rm bench timing --phase evaluation      # s/oración medidos y horas que faltan
```
`report.md` (por dirección):
- **Calidad**: chrF++ con IC 95 %, BLEU, TER, Δ frente a la copia del origen y su p (bootstrap / aleatorización, Holm), formato, cobertura.
- **Tiempos**: latencia interactiva (media, mediana, p95; fase `latency`), duración de las peticiones tal como se ejecutaron
  y segundos de reloj por oración. Son mediciones: los límites los aplicas tú.
- **Estabilidad** de los modelos por API: σ y rango de chrF++ entre ejecuciones y % de oraciones idénticas.
- **Contrastes por pares**: cada brazo frente a sin RAG (**Δ = con RAG − sin RAG**), brazos entre sí (ablación) y cada modelo
  frente al de mayor chrF++; p de los dos contrastes, con y sin Holm. Explicación para la memoria: `docs/ESTADISTICA.md`.

`figures/`: `metrica_<dir>.png`, `efecto_rag_<dir>.png`, `calidad_latencia_<dir>.png`, `estabilidad_api.png`.
Cada carpeta de sistema (`<modelo>` o `<modelo>+rag-<brazo>`) guarda `runN.jsonl` (origen, referencia, salida, referencias
recuperadas, tiempos, tokens), `meta.json` (modelo, precisión, parámetros de generación, brazo y fuentes) y `timing.json`.

## 4. Qué se ha optimizado (sin tocar pesos ni parámetros de los modelos)
- Un solo arranque de modelo (o de `llama-server`) para las 4 configuraciones, en vez de uno por configuración.
- Cola continua de peticiones en APIs y `llama-server` (no se espera a que termine cada lote).
- Reparto entre claves con control de ritmo por clave; los 429 por minuto enfrían solo esa clave.
- Recuperación del RAG en memoria y calculada una vez por oración.
- Contrastes estadísticos en paralelo por procesos; COMET se carga una sola vez.

## 5. Límites que deben constar en la memoria
- El castellano es la traducción de Bonifacio del Carril, no el texto del que partió la versión leonesa.
- 110 pares tienen `revisar: true` (similitud baja) en `prencipicu_pares.jsonl`; el banco los incluye todos.
- NLLB-200 y M2M-100 no tienen código para el leonés: usan el del asturiano (`ast`).
- Los textos (libro y diccionarios) tienen derechos: `.gitignore` los excluye; publica código, identificadores y resultados.
- `orthographic_norm` sigue sin definir (`null`); si se define, se añade como un paso de la misma plantilla en todas las configuraciones.
- Razonamiento **activado** en los modelos que lo permiten (Qwen3, gpt-oss-120b, Gemini), con el nivel por defecto de cada uno.
  Se elimina de la salida antes de puntuar y se registra (`Razonamiento/oración`); explica las latencias altas.
  `max_new_tokens` = 4096 para todos (incluye el razonamiento). En llama-server cada hueco necesita 5120 tokens de contexto
  (`ctx = np × 5120`); el banco lo comprueba al cargar. Si la caché KV no cabe en la GPU, baja `ngl` (no afecta a los pesos).

## 6. Instalación de llama.cpp, perfiles y GPU
Sin cambios respecto a v2: binario de llama.cpp (Vulkan o CUDA) en el anfitrión, `BENCH_PROFILE=laptop` en `.env`, `ngl` por
modelo en `configs/models.yaml` (`serve-cmd --model <m>` para ajustarlo), `.wslconfig` con `memory=10GB` en Windows.
Los GGUF se generan en F32 desde los pesos originales y el backend rechaza cualquier GGUF que no sea F32 puro.

## Pruebas
`docker compose run --rm --entrypoint pytest bench -q` (datos sintéticos y backends simulados; no descarga modelos).
