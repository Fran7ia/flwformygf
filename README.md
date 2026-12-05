# Ramo Digital Interactivo — Lirios y Tulipanes Rosa

Experiencia web interactiva en **WebGL + GLSL** sobre fondo negro puro (`#000000`) que muestra un sobre de lujo del cual emerge un ramo abundante ("estilo buchón") de **lirios rosa y tulipanes rosa** hiperdetallados, acompañado del mensaje:

> *"Voy a dejar de amarte cuando estas flores marchiten"*

---

## Estructura del Proyecto

```text
ramo-lirios-tulipanes/
├── generador_geometria.py   # Script en Python (NumPy) que calcula la geometría 3D y genera flores_data.json
├── flores_data.json         # Datos 3D estáticos (malla botánica, normales, UVs, puntos, HAIR y CONN)
├── index.html               # Estructura HTML5, sobre interactivo 3D y frase principal
├── style.css                # Estilos responsivos, acabados del sobre y tipografía
├── script.js                # Motor WebGL nativo con shaders GLSL fotorrealistas e interacción táctil/ratón
└── README.md                # Guía para probar con Open Live Server y subir directamente a GitHub Pages
```

---

## 1. Probar en Visual Studio Code con Open with Live Server

### Paso 1: Generar (o regenerar) `flores_data.json` con Python
Abre la carpeta del proyecto en **Visual Studio Code**, abre la terminal integrada (`Ctrl + ñ` o **Terminal → New Terminal**) y ejecuta:

```bash
pip install numpy
python generador_geometria.py
```

Esto generará el archivo estático `flores_data.json` (~4.9 MB) con toda la geometría 3D calculada.

> **Importante:** En producción (GitHub Pages) no se ejecuta Python; toda la web funciona con archivos 100 % estáticos.

### Paso 2: Abrir con Live Server
1. En VS Code instala la extensión **Live Server** (de *Ritwick Dey*) si aún no la tienes.
2. Haz clic derecho sobre `index.html` y selecciona **Open with Live Server**.
3. Se abrirá automáticamente en tu navegador local (por ejemplo `http://127.0.0.1:5500/index.html`).

> *Nota:* No abras `index.html` con doble clic directo (`file://`), porque el navegador bloquea la lectura de `flores_data.json` por seguridad CORS. Usa siempre **Open with Live Server** o GitHub Pages.

---

## 2. Cómo subir directamente a GitHub y activar GitHub Pages (sin usar comandos `git`)

Puedes subir todo directamente desde tu navegador web:

1. Entra a [github.com](https://github.com) e inicia sesión en tu cuenta.
2. Haz clic en el botón **`+`** (arriba a la derecha) → **New repository**.
3. Escribe un nombre para el repositorio (por ejemplo `ramo-flores`), déjalo en **Public**, y haz clic en **Create repository**.
4. En la página del repositorio recién creado, haz clic en el enlace azul **uploading an existing file** (o en el botón **Add file → Upload files**).
5. Arrastra y suelta **todos los archivos del proyecto** desde tu carpeta:
   - `index.html`
   - `style.css`
   - `script.js`
   - `flores_data.json`
   - `generador_geometria.py`
   - `README.md`
6. Espera a que terminen de cargarse las barras de progreso (son ~5 MB en total, por lo que sube rápido y sin problema en la web de GitHub), escribe un mensaje corto abajo (por ejemplo `Subir ramo interactivo`) y pulsa el botón verde **Commit changes**.
7. Ve a la pestaña **Settings** de tu repositorio → menú izquierdo **Pages**.
8. En **Build and deployment → Source**, deja **Deploy from a branch**.
9. En **Branch**, selecciona **`main`** y carpeta **`/ (root)`**, luego haz clic en **Save**.
10. Espera 1 o 2 minutos, recarga la página de **Settings → Pages** y aparecerá arriba el enlace público de tu página (`https://tu-usuario.github.io/ramo-flores/`), lista para abrir y compartir en PC o celular.

---

## Controles Interactivos

- **Sobre inicial:** Haz clic o toca el sobre para animar la solapa y desplegar el ramo.
- **Rotar el ramo:** Arrastra con el ratón o desliza con un dedo en el celular.
- **Acercar / alejar:** Rueda del ratón o pellizco con dos dedos (*pinch-to-zoom*).
- **Botones superiores:** **Centrar** restablece el ángulo inicial y **Sobre** vuelve a mostrar la carta cerrada.
