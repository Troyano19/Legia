# Contrastes de significación del banco (para la sección de metodología)

SacreBLEU es la **librería** con la que se calculan las métricas y los contrastes (Post, 2018); los **contrastes** son los dos
que implementa en `sacrebleu.significance.PairedTest` (versión registrada en `environment.json`). El banco aplica los dos
sobre chrF++ y sobre las mismas *n* oraciones en ambos sistemas (diseño pareado).

Notación: sistemas A y B, métrica de corpus *M* (chrF++), diferencia observada `d = |M(B) − M(A)|`.
Hipótesis nula **H0**: A y B tienen la misma calidad (la diferencia de *M* es 0). Contraste bilateral. Nivel α = 0,05.

## 1. Remuestreo bootstrap pareado (Koehn, 2004) — `test_type="bs"`
1. Se extraen *B* remuestras (`metrics.bootstrap_samples`, por defecto B = 1000) de *n* oraciones **con reemplazo**; cada
   remuestra usa **los mismos índices** para A y para B (por eso es pareado).
2. En cada remuestra *b* se recalcula la métrica de corpus de ambos sistemas y `d_b = |M_b(B) − M_b(A)|`.
3. Las diferencias se centran restando su media (`d_b − media(d)`), que es la forma de simular H0, y
   `p = (c + 1) / (B + 1)`, con `c` = número de remuestras en que `d_b − media(d) > d`.
4. El mismo remuestreo da, para cada sistema, la media bootstrap y el **intervalo de confianza del 95 %** por percentiles
   (se descarta el 2,5 % de cada cola); el banco lo muestra como `[media − ci, media + ci]`.

## 2. Aleatorización aproximada (Riezler y Maxwell, 2005) — `test_type="ar"`
1. Se hacen *R* ensayos (`metrics.ar_trials`, por defecto R = 10 000). En cada uno, para cada oración se **intercambian
   al azar** (probabilidad 1/2) las salidas de A y de B, lo que genera dos pseudosistemas.
2. Se calcula `d_r = |M_r(A') − M_r(B')|` y `p = (c + 1) / (R + 1)`, con `c` = número de ensayos en que `d_r > d`.
   Bajo H0 las etiquetas «A» y «B» son intercambiables, así que `d` no debería ser extrema entre las `d_r`.

## Por qué los dos, y cuál es el principal
- El **bootstrap pareado** es el contraste principal: es el estándar en traducción automática, no asume normalidad y, además
  del p-valor, proporciona los intervalos de confianza que se muestran en las tablas.
- La **aleatorización aproximada** hace menos supuestos (solo intercambiabilidad bajo H0, no que la muestra represente a la
  población) y es más conservadora frente a errores de tipo I (Riezler y Maxwell, 2005). Se informa como comprobación de
  robustez: si los dos contrastes coinciden, la conclusión no depende del método.
- Coste: las estadísticas por oración se calculan una vez y cada remuestra solo las suma, así que añadir el segundo contraste
  cuesta 1–2 s por comparación (y las comparaciones se reparten entre los núcleos del procesador).

## Comparaciones múltiples
Dentro de cada familia de comparaciones y dirección (cada brazo de RAG frente a sin RAG; brazos entre sí; cada modelo frente
al de mayor chrF++; cada sistema frente a la copia del origen) los p-valores se corrigen con **Holm-Bonferroni** (Holm, 1979).

## Reproducibilidad y casos particulares
- El generador de SacreBLEU usa la semilla fija `SACREBLEU_SEED=12345`.
- Si las salidas de A y B son idénticas no hay nada que contrastar y se informa p = 1 (SacreBLEU daría 1/(B+1), un artefacto).
- Modelos locales: una ejecución (temperatura 0, deterministas). Modelos por API: 3 ejecuciones; en las tablas, media ±
  desviación típica entre ejecuciones, y en los contrastes se usa la ejecución 1.
- Signo: en todas las tablas `Δ = chrF++(B) − chrF++(A)`; en el efecto del RAG, A = sin RAG y B = con RAG.

## Referencias
- Koehn, P. (2004). *Statistical Significance Tests for Machine Translation Evaluation*. EMNLP.
- Riezler, S. y Maxwell, J. T. (2005). *On Some Pitfalls in Automatic Evaluation and Significance Testing for MT*. ACL Workshop.
- Holm, S. (1979). *A Simple Sequentially Rejective Multiple Test Procedure*. Scandinavian Journal of Statistics.
- Post, M. (2018). *A Call for Clarity in Reporting BLEU Scores*. WMT.
- Popović, M. (2017). *chrF++: words helping character n-grams*. WMT.
