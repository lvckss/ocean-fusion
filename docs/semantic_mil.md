# Rama semántica congelada: protocolo v1

Implementación reutilizable: `bigfive/mil.py`. Orquestación, análisis, fusión e
informe: `experiments/semantic_mil/`. Salidas nuevas, sin sobrescribir otras ramas:
`experiments/results/semantic_mil_v1/`.

## Puesta en marcha y seguimiento

```sh
uv run python -m experiments.semantic_mil.launch
uv run python -m experiments.semantic_mil.run --status
tail -f experiments/results/semantic_mil_v1/daemon.log
tail -f experiments/results/semantic_mil_v1/training.log
```

`systemd_unit.txt` contiene el nombre del servicio de usuario y `supervisor.pid`
su PID. `systemctl --user status NOMBRE` consulta el servicio. Es independiente
del terminal, de Codex y de la sesión de inferencia. `Restart=on-failure`, límite
de memoria 16 GiB y swap deshabilitado. Si no existe systemd, el lanzador ofrece
doble fork como alternativa; el mecanismo usado queda explícito en las salidas.
Un reinicio manual del mismo servicio reanuda los checkpoints; no hay necesidad
de borrar archivos ni reiniciar experimentos terminados. El servicio transitorio
no pretende sobrevivir a apagar/reiniciar físicamente el ordenador.

El supervisor **nunca señala, interrumpe ni reinicia la extracción**. Solo lee sus
manifiestos y PID. Mientras la extracción esté incompleta y sin proceso activo,
permanece en `BLOCKED_EMBEDDINGS_FAILED`, registra el problema y no usa la GPU.
Si una extracción autorizada por separado vuelve a avanzar y completa los cuatro
encoders, continuará automáticamente. No entrena hasta que estén completos y el
proceso extractor haya terminado. Un fallo de integridad deja
`BLOCKED_INVALID_EMBEDDINGS`, con causa y traceback, sin entrenamientos.

Después verifica todos los cuerpos, IDs, orden, autores, splits, cobertura,
dimensiones, dtype, flags, finitud, normas y hashes. Ejecuta las pruebas CPU y un
smoke test GPU sintético, sin encoders. Lanza un único trabajador secuencial.
Recupera hasta tres fallos del trabajador; systemd también puede recuperar al
supervisor. Los checkpoints de época conservan AdamW, RNG CPU/CUDA, mejor estado,
paciencia e historial. Un único lock impide duplicar supervisores/trabajadores.

## Modelos y datos

Se comparan 4 encoders × 4 arquitecturas: media + Ridge, media + MLP, atención
compartida + MLP y atención independiente por rasgo (HTSA) + MLP. Ningún encoder
se carga ni se vuelve a inferir. Se leen los memmaps de posts de v3 en solo lectura.
No se cambia el filtro común: excluye resultados explícitos Big Five y conserva
las conversaciones/autoinformes MBTI y eneagrama permitidos por el corpus actual.

B/C/D usan exactamente cinco cabezas MLP independientes, anchura 16, GELU y dropout
0,2. C añade una consulta lineal de D parámetros; D añade cinco consultas (5D).
Las consultas usan su propio generador RNG: las cabezas y el flujo de dropout
parten igual con la misma semilla. No hay proyecciones profundas por publicación.
La diferencia de capacidad es aproximadamente +1,25 % / +6,25 % frente a B.

El antiguo MIL RoBERTa tenía fracciones efectivas próximas a 1 y RMSE medio
29,8344 frente a 29,8159 del control uniforme. Eran otros embeddings/corpus y
64 bloques; esos RMSE no constituyen una comparación directa con esta rama.
Aquí las componentes se estandarizan con momentos por post equilibrados por
autor, ajustados solo con los autores de fit. Las consultas parten cerca de
uniforme, sin la penalización L2 fuerte anterior. No se fuerza selectividad
mediante una penalización de entropía: si sigue siendo uniforme se informa.

Todos los posts de cada autor participan, incluidos los 51.921 del mayor bag.
Se usa lectura perezosa y lotes limitados por padding (65.536 posiciones × D).
Un bag mayor al presupuesto se procesa solo y completo. La atención lineal no
crea atención cuadrática entre posts. No se cargan todos los embeddings en VRAM.
Los lotes lógicos son de 16 autores; se acumulan gradientes de microlotes para
que el tamaño del bag no cambie su peso en la pérdida. La atención y softmax
usan FP32; las cabezas usan AMP BF16 en CUDA. La pérdida es MSE por autor sobre
sus rasgos observados (escalada por la constante 100²), incluyendo etiquetas 0.
Sin texto se predice la media observada del train correspondiente; durante el
fit, sus features nulas participan en el intercepto, como en el Ridge histórico.

## Validación y selección

Se conservan los cinco folds de autores y la semilla 20261125, comprobados contra
los archivos de TF-IDF. Dentro de cada train externo hay tres folds internos.
Cada candidato **fijo** produce predicciones OOF internas que no han visto las
etiquetas de su autor: el early stopping usa un 20 % del TRAIN interno, separado
de su validación OOF. Después se reajusta en el train interno completo con esas
épocas. El refit externo usa la mediana de las tres épocas. La normalización se
reajusta en cada fit, incluido el subconjunto de early stopping.

Se prueban dos candidatos comunes B/C/D: AdamW (lr 0,001, wd 0,01) y (lr 0,003,
wd 0,001), con máximo 25 épocas y paciencia 5. Ridge prueba los siete alphas
históricos. El criterio es RMSE medio por rasgo sobre OOF interno concatenado.
La segunda semilla fija configuración y épocas de la primera; no se selecciona
una semilla mirando sus resultados externos. Se generan predicciones de test
después de seleccionar únicamente con train; sus etiquetas no se usan.

## Fusión rigurosa

Se reutilizan en solo lectura los `calibration_*.joblib` del ensemble v3 y se
comprueban sus máscaras, autores implícitos, folds, hashes de etiquetas de fit y
la reconstrucción exacta de sus predicciones externas. No se usa el OOF global
de otras ramas como diseño para ajustar pesos dentro de un fold: sus modelos
podrían haber visto las etiquetas de ese fold.

La unidad de selección es el stack completo. Los diseños base son predicciones
de candidatos fijos crossfit, sin sus propias etiquetas (incluido early stopping).
El entrenamiento externo selecciona los candidatos y los pesos. La proporción
TF-IDF/estilo reproduce la referencia existente y se fija al evaluar la aportación
semántica. La combinación de esas columnas con pesos ya ajustados es un **diseño
de entrenamiento meta**, no una evaluación independiente del ensemble aprendido.
La evaluación independiente es siempre el fold externo que no participó en nada.

Se publican las 16 fusiones marginales y un selector por rasgo entre ellas y
la referencia con peso semántico cero. El selector decide únicamente en train
externo. Este selector anidado es la estimación principal; el mínimo del ranking
OOF global es descriptivo y no se reutiliza como una estimación no sesgada de
selección. Las comparaciones múltiples individuales son exploratorias.

## Diagnósticos e informe

Se guardan RMSE global, medio, por rasgo y fold, máscaras, autores de fit, OOF,
test, tiempos, parámetros, RSS muestreado cada 100 ms y VRAM máxima reservada.
Los tiempos de fit incluyen búsqueda y evaluación para early stopping; las
predicciones de calibración, externas, réplica y panel se contabilizan aparte.
El high-water RSS del proceso también queda en cada checkpoint como cota.

Los memmaps de atención conservan todos los pesos por post: train usa modelos
outer-OOF y test el refit completo. Se registran entropía normalizada, exp(entropía),
inverse Simpson, fracción efectiva, máximo, masas top-10/top-1 %, similitud entre
rasgos e IDs de los tres posts extremos de cada autor. N=1 tiene entropía
normalizada 1 por convenio, y N<=1 no cuenta en tasas de colapso.

La estabilidad entre semillas usa las mismas configuraciones y épocas. Entre
folds se comparan las distribuciones sobre un panel fijo de 24 autores test,
elegido por hash de username y sin etiquetas. Solo sirve como diagnóstico: no
influye en ninguna selección. Se guardan divergencia JS, Spearman y solapamiento
top-10. No se interpretan los pesos como explicaciones causales.

El informe automático es `REPORT.md`/`REPORT.html`: ablaciones de arquitectura,
atención, volumen, correlación de predicciones/residuos con TF-IDF/estilo, pesos y
modelos elegidos, diferencias pareadas por autor/fold e intervalos bootstrap
estratificados por fold. El bootstrap conserva juntos los cinco rasgos de cada
autor y condiciona a los modelos OOF ya ajustados; no representa la incertidumbre
de reentrenar todo el procedimiento en una nueva muestra.

Fuentes: [Attention-based MIL](https://proceedings.mlr.press/v80/ilse18a.html),
[PyTorch AMP](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).
