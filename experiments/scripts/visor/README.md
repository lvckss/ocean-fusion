# Entre líneas

Visor local para los posts y las etiquetas de personalidad de los autores. No instala dependencias ni utiliza servicios externos. Necesita Python 3 con SQLite FTS5 (disponible en este equipo).

## Abrir

Desde la carpeta `P5`:

```sh
./visor/iniciar.sh
```

Abre **http://127.0.0.1:8765** en el navegador. Mantén esa terminal abierta mientras uses el visor. Para cerrarlo, pulsa `Ctrl+C`.

También puedes ejecutar `python3 visor/server.py`. Si el puerto está ocupado, utiliza `./visor/iniciar.sh --port 8766` y abre el puerto indicado.

## Qué puedes hacer

- Buscar palabras en los 3.125.358 posts, sin cargar todo el corpus en el navegador.
- Combinar conjunto train/test, autor, longitud y rango de un rasgo.
- Leer el texto completo, copiarlo y abrir el perfil de su autor.
- Explorar los 1.611 autores y comparar hasta cuatro perfiles.
- Consultar las distribuciones de longitud, autores más activos y medias de rasgos.
- Guardar hasta 500 posts en este navegador.
- Exportar **todos** los posts filtrados a CSV, con texto, conjunto y rasgos.

La búsqueda de posts exige todas las palabras introducidas; no distingue mayúsculas ni acentos. No admite operadores ni busca fragmentos dentro de palabras. En la vista Autores, busca fragmentos del nombre. Pulsa `/` para enfocar la búsqueda y `Esc` para cerrar una lectura.

## Datos y criterios

Lee `authors_train.csv`, `authors_test.csv` y los posts de `P5/data/`, independientemente de la carpeta desde la que se arranque el visor. Si existe `posts_v2.csv`, lo usa directamente y omite las dos partes para no contar el corpus dos veces. Si no existe, lee los archivos `posts_v2_parte_*.csv` en orden.

Si mueves los CSV a otra carpeta, indica su ruta al arrancar:

```sh
./visor/iniciar.sh --data-dir /ruta/a/los/datos
```

Los valores vacíos de personalidad se conservan como ausentes, también en train. Un cero es un valor válido. Las medias excluyen celdas vacías y ponderan cada autor por igual. Los rasgos pertenecen al autor; no se infieren a partir de sus posts. Su escala de 0 a 100 no representa una probabilidad.

No hay fechas en los CSV. Los identificadores corresponden a la posición de cada post en el archivo. Las palabras se cuentan separando por espacios y saltos de línea. El texto original se conserva; no se ejecuta HTML ni se interpreta Markdown de los posts.

El índice SQLite se guarda en `visor/data/corpus.sqlite` (aproximadamente 1,3 GB). Ya está preparado para estos archivos. Al cambiar el tamaño o la fecha de modificación de un CSV, se reconstruye automáticamente. La preparación inicial puede tardar unos minutos y se indica en pantalla. Puedes borrar el índice con el visor cerrado: se regenerará en la siguiente apertura.

Los guardados se almacenan en el navegador para el origen y puerto utilizados. Si sustituyes el corpus por otro, sus identificadores podrían cambiar y conviene vaciar los guardados.

## Verificación

```sh
python3 -m unittest discover -s visor/tests -v
```

Las pruebas cubren importación, búsqueda, valores ausentes, filtros combinados, paginación, exportación completa y reconstrucción del índice sin necesitar un puerto de red.
