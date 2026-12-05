> **Banco v3**: la ablación usa una base por brazo (`data/rag/<brazo>`), construida con `rag-setup` solo con las fuentes de
> ese brazo (bench.yaml > rag.arms) y sin palabras gramaticales. Se ejecuta con `run --arms none pallabreiru alderique ambas`
> (o `--arms all`). Lo que sigue describe el recuperador, que no ha cambiado respecto al v2.

# RAG del banco de pruebas

Base de conocimiento (pares, vocabulario, notas) + recuperacion hibrida (ChromaDB denso + BM25, fusion RRF).
El resultado se inserta en el bloque `<referencia>` del prompt (variante de la figura 4 del TFG).

## Instalacion (una vez)
1. Anade al final de `requirements.txt`:
   ```
   chromadb>=0.5
   rank-bm25>=0.2.2
   sentence-transformers>=3.0
   ```
2. Anade a `configs/bench.yaml` (antes de `results_dir`) el bloque `rag:` de abajo.
3. `docker compose build bench`

```yaml
rag:
  kb_dir: data/rag
  include_varieties: null   # null = todo; [leonés] = solo entradas de esa variedad (un indice por combinacion)
  embedder: intfloat/multilingual-e5-small   # "hashing" = sin modelo (solo pruebas o sin red)
  k_pairs: 3
  k_lexicon: 8
  k_notes: 2
  rrf_k: 60
  weights: {dense: 1.0, bm25: 1.0}
  max_chars: 1800
  leak: {ngram: 3, overlap: 0.6}
```

## Formatos de entrada
| Tipo (`--type`) | Fichero | Contenido |
|---|---|---|
| `pair` | .tsv / .csv / .jsonl con columnas `es`, `leon` | oraciones paralelas (ejemplos de traduccion) |
| `lexicon` | igual, mas `pos` y `note` opcionales | `leon` = cabeza; `es` = equivalente(s) separados por `;` |
| `text` | .txt / .md | gramatica, ortografia, explicaciones (se trocea por parrafos, ~700 caracteres) |

Cada entrada guarda `source`, `license` y el nombre del fichero, para poder citarla en la memoria.

## Importar el vocabulario (sin normas)
Formato `{id, documento, metadatos}`; se detecta solo con `--type auto` y la procedencia, licencia y variedad salen de los metadatos.
```powershell
docker compose run --rm bench rag-ingest data\fuentes\wiktionary_leones_es.jsonl data\fuentes\apertium_spa_ast.jsonl --type auto
```
* `wiktionary_leones_es.jsonl`: las 332 entradas de Wiktionary con la glosa traducida al castellano + 48 variantes
  ortograficas/regionales. Las variantes solo se usan en leon2es. Revisa `wiktionary_traducciones_revisar.tsv`.
* Apertium: se descartan los pares con castellano == asturiano (37 %) y los duplicados.
* Las normas (`normas_alla.jsonl`) no se importan por ahora; si se quieren probar mas adelante, `rag-ingest ... --type auto` y `--rag-opt k_notes=2`.
* Cada entrada guarda `variety`; con `include_varieties` se hacen los experimentos por variedad.
* LIMITACION: el vocabulario se busca por forma exacta (+ plural en -s/-es). Los verbos conjugados
  ("bebe", "piensa") no se encuentran; solo los infinitivos. Para cubrirlos hace falta un lematizador de castellano.

## Lexico normalizado (recomendado)
Las cuatro fuentes de vocabulario (Wiktionary, L'Alderique, Pallabreiru, Apertium) se unen en un solo fichero,
`lexico_normalizado.jsonl` (esquema `lexico-norm-1`), con un registro por (variedad, lema). Hay que distinguir
**equivalentes** (palabras que se pueden poner en la traduccion) de **definiciones** (explican el significado):
Pallabreiru y L'Alderique mezclan ambas cosas en el lado castellano.
```powershell
docker compose run --rm bench rag-lexicon --wiktionary data\fuentes\wiktionary_leones_es.jsonl --alderique data\fuentes\diccionario_leones_completo.json --pallabreiru data\fuentes\pallabreiru_leones.json --apertium data\fuentes\apertium_spa_ast.jsonl --out data\fuentes\lexico_normalizado.jsonl --review 150
docker compose run --rm bench rag-ingest data\fuentes\lexico_normalizado.jsonl --type auto
```
Genera tambien `lexico_normalizado.report.json` (recuentos) y `lexico_normalizado.revision.tsv` (muestra estratificada para
revisar a mano la clasificacion: rellena `ok` / `tipo_correcto`).

Clasificacion de cada equivalente (`tipo`, `conf`):
* `equivalente` (1-2 palabras, o palabra conocida del vocabulario castellano de las fuentes estructuradas): alta / media.
* `locucion` / `expresion` (lema de varias palabras, o con ¡ ! ¿ ?): media o alta si es una sola palabra.
* `glosa` (definicion: cabeza generica como "persona que...", oraciones de relativo, mas de 6 palabras): baja.
  Las glosas se guardan como `definiciones` y **nunca** se usan para traducir castellano→leones.
* Si dos o mas fuentes coinciden, la confianza pasa a alta. Los pares identicos (castellano == leones) se conservan solo como marca
  para que la lematizacion no los "corrija".

Recuperacion:
* es→leones: se buscan los equivalentes (con lematizacion de respaldo: "bebe" → beber) y se ordenan los lemas por variedad
  (leones antes que asturiano), confianza, tipo, numero de fuentes, no ser nombre propio, parecido ortografico y orden del sentido.
  Las interjecciones de una sola palabra (¡hombre!) no se indexan como equivalente de "hombre".
* leones→es: se devuelven los equivalentes; si no hay, las definiciones aparecen como "Significados (no son traducciones literales)".
  Si hay equivalente y otra acepcion, se anota `[otro sentido: ...]`.

Opciones (`--rag-opt`): `lex_min_conf` (alta|media|baja), `lex_max_variants`, `lex_defs`, `max_def_chars`, `lemmatize`.
Ejemplos de ablacion: `--rag-opt lex_defs=false`, `--rag-opt lex_min_conf=alta`, `--rag-opt lemmatize=false`,
`--rag-opt "include_varieties=[leonés]"`.

Limitaciones: la clasificacion es heuristica (revisar la muestra); las definiciones de L'Alderique estan truncadas a 50 caracteres;
el vocabulario asturiano (Apertium) no es leones; algunos verbos solo tienen sentidos figurados en las fuentes; **licencias**:
Apertium GPL-3.0 y Wiktionary CC BY-SA 4.0; L'Alderique y Pallabreiru no declaran licencia (citar y pedir permiso).

## Comandos
```powershell
docker compose run --rm bench rag-ingest data\fuentes\dic.tsv --type lexicon --source "Diccionariu Llionés (Bartolomé)" --license "pendiente de permiso"
docker compose run --rm bench rag-ingest data\fuentes\gramatica.txt --type text --lang es --source "..." --license "..."
docker compose run --rm bench rag-stats
docker compose run --rm bench rag-build                      # reconstruye el indice (tambien se hace solo si cambian las entradas)
docker compose run --rm bench rag-search --direction es2leon --text "Frase de prueba."
docker compose run --rm bench run --phase evaluation --rag --models gemma-3-1b gpt-oss-120b
docker compose run --rm bench evaluate --phase evaluation
```

* Los resultados con RAG van a `results/<fase>/<modelo>+rag/` y aparecen como filas aparte en el informe.
* Cada registro guarda `refs` (texto enviado), `refs_n`, `rag_s` (tiempo de recuperacion) y `latency_s` (solo el modelo).
  Tiempo total con RAG = `rag_s` + `latency_s`.
* Los traductores especializados (NLLB, M2M) se omiten con `--rag`: no admiten contexto en el prompt.

## Anti-fuga
`rag-ingest` descarta toda entrada (pares y notas) que coincida o sea casi duplicada (>= 60 % de trigramas de palabras)
de cualquier frase de `validation`, `screening` o `evaluation`. En la recuperacion tambien se excluye cualquier entrada
identica a la frase consultada. `--keep-eval` lo desactiva (no recomendado). El vocabulario no se filtra.

IMPORTANTE: los 325 pares de `data/pairs.tsv` estan repartidos entre los tres subconjuntos, asi que no sirven como
conocimiento. Hacen falta pares nuevos (resto del corpus ES-AST, si se quiere esa variante) o fuentes distintas.

## Variantes (ablaciones) sin tocar bench.yaml
`--rag-opt CLAVE=VALOR ...` sobrescribe opciones del bloque `rag:` solo en esa ejecucion y `--rag-tag` pone nombre a la carpeta
de resultados (`<modelo>+rag-<tag>`), asi las variantes no se pisan. Cada variante aparece como fila aparte en el informe.
```powershell
# RAG con vocabulario, sin normas
docker compose run --rm bench run --phase evaluation --rag --rag-tag vocab --rag-opt k_notes=0 --models gemma-3-1b
# RAG con vocabulario + normas
docker compose run --rm bench run --phase evaluation --rag --rag-tag vocab-normas --rag-opt k_notes=2 --models gemma-3-1b
# Solo entradas en leonés (Wiktionary)
docker compose run --rm bench run --phase evaluation --rag --rag-tag leones --rag-opt "include_varieties=[leonés]" --models gemma-3-1b
```
