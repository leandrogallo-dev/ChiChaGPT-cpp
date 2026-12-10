```text
 ▄████████    ▄█    █▄     ▄█   ▄████████    ▄█    █▄       ▄████████
███    ███   ███    ███   ███  ███    ███   ███    ███     ███    ███
███    █▀    ███    ███   ███▌ ███    █▀    ███    ███     ███    ███
███         ▄███▄▄▄▄███▄▄ ███▌ ███         ▄███▄▄▄▄███▄▄   ███    ███
███        ▀▀███▀▀▀▀███▀  ███▌ ███        ▀▀███▀▀▀▀███▀  ▀███████████
███    █▄    ███    ███   ███  ███    █▄    ███    ███     ███    ███
███    ███   ███    ███   ███  ███    ███   ███    ███     ███    ███
████████▀    ███    █▀    █▀   ████████▀    ███    █▀      ███    █▀
```

# ChiCha 🧉

**ChiCha** es un mini modelo de lenguaje tipo GPT **escrito completamente desde cero en C++**: tokenizador BPE, transformer con *backpropagation* hecho a mano, optimizador Adam, entrenamiento en CPU y chat por consola. No usa PyTorch ni ningún framework de deep learning; solo [OpenBLAS](https://www.openblas.net/) para multiplicar matrices y OpenMP para paralelizar.

Está entrenado como un chat chiquito (formato `<|user|>` / `<|assistant|>`) con conversaciones en español e inglés.

---

## Tabla de contenidos

1. [Características](#características)
2. [Estructura del repo](#estructura-del-repo)
3. [Requisitos](#requisitos)
4. [Cómo probarlo](#cómo-probarlo)
5. [Cómo se conecta todo](#cómo-se-conecta-todo)
6. [Dataset](#dataset)
7. [Tokenizador (BPE)](#tokenizador-bpe)
8. [Arquitectura del modelo](#arquitectura-del-modelo)
9. [Entrenamiento](#entrenamiento)
10. [Generación](#generación)
11. [Archivos generados](#archivos-generados)
12. [Cambiar el tamaño del modelo](#cambiar-el-tamaño-del-modelo)
13. [Problemas frecuentes](#problemas-frecuentes)
14. [Limitaciones e ideas](#limitaciones-e-ideas)
15. [Créditos](#créditos)

---

## Características

- **Tokenizador BPE a nivel de bytes**, entrenado desde cero, sin tokens desconocidos (cualquier texto UTF-8 se puede codificar).
- **Transformer decoder-only** (estilo GPT) con forward y backward escritos a mano: embeddings, atención multi-cabeza causal, feed-forward, normalización y pérdida cross-entropy fusionada con softmax.
- **Adam** con recorte de gradiente y *learning rate* con warmup + cosine decay.
- **Entrenamiento data-parallel en CPU**: una réplica del modelo por hilo, con gradientes sumados antes de cada paso del optimizador.
- **Codificación paralela** del dataset con OpenMP.
- **Generación** con temperatura y top-k.

---

## Estructura del repo

```text
ChiCha/
├── dataset/
│   ├── convert_dataset.py        # arma dataset_entrenamiento.txt desde OASST2
│   └── saves/                    # (generado) vocab, merges, tokens y pesos
├── src/
│   ├── model.h                   # tensores, Adam, atención, GPT, sampling, guardado de pesos
│   ├── tokenizer.h               # tokenizador BPE (codificar / decodificar / guardar / cargar)
│   ├── tokenization.cpp          # entrena el BPE y tokeniza el dataset completo
│   ├── train.cpp                 # bucle de entrenamiento
│   └── generate.cpp              # chat por consola
├── Makefile
├── requirements.txt
└── README.md
```

---

## Requisitos

| Herramienta | Para qué |
|---|---|
| `g++` con C++17 y OpenMP | compilar |
| OpenBLAS (`libopenblas-dev` en Debian/Ubuntu) | multiplicación de matrices |
| Python 3 + `datasets` | solo para descargar y preparar el dataset |

```bash
sudo apt install build-essential libopenblas-dev python3-pip
```

El código incluye `<openblas/cblas.h>`. Si en tu distro el header está en otra ruta, ajustá ese `#include` en `src/model.h`.

---

## Cómo probarlo

> Todos los comandos se corren **desde la raíz del repo**: las rutas (`dataset/saves/`) son relativas.

```bash
# 1. Dataset
pip install -r requirements.txt
python dataset/convert_dataset.py

# 2. Compilar los tres programas
make

# 3. Entrenar el tokenizador y tokenizar el dataset
./tokenization

# 4. Entrenar el modelo
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores ./train

# 5. Chatear
./generate
```

Detalles de cada paso:

| Paso | Comando | Qué hace | Salida |
|---|---|---|---|
| 1 | `python dataset/convert_dataset.py` | descarga OASST2 y arma el texto de entrenamiento | `dataset/dataset_entrenamiento.txt` |
| 2 | `make` | compila `tokenization`, `train` y `generate` | binarios en la raíz |
| 3 | `./tokenization` | entrena BPE (si no hay uno guardado) y tokeniza todo el dataset | `vocab.txt`, `merges.txt`, `tokens.bin` |
| 4 | `./train` | entrena y va guardando pesos | `weights.bin` |
| 5 | `./generate` | chat interactivo (línea vacía para salir) | — |

Por defecto `make` compila con `-march=native`. Para apuntar a otra arquitectura: `make ARCH=znver1`. Para borrar los binarios: `make clean`.

Ejemplo de sesión:

```text
escribe un texto y Enter (linea vacia para salir)

> hola
¡Hola! ¿En qué puedo ayudarte hoy?
```

> `train` retoma desde `weights.bin` si ya existe, así que podés cortar y seguir entrenando más tarde.

---

## Cómo se conecta todo

### Pipeline de datos

```mermaid
flowchart LR
    A["OpenAssistant/oasst2"] -->|"convert_dataset.py"| B["dataset_entrenamiento.txt"]
    B -->|"./tokenization"| C["vocab.txt + merges.txt"]
    B -->|"./tokenization"| D["tokens.bin"]
    C --> E["./train"]
    D --> E
    E -->|"cada 500 pasos"| F["weights.bin"]
    C --> G["./generate"]
    F --> G
```

### Dependencias entre archivos de código

```mermaid
flowchart TB
    TH["tokenizer.h"]
    MH["model.h"]
    TOK["tokenization.cpp"] --> TH
    TR["train.cpp"] --> TH
    TR --> MH
    GEN["generate.cpp"] --> TH
    GEN --> MH
```

- `tokenizer.h` no depende de nada del modelo. Además del tokenizador trae `save_ids` / `load_ids` (formato de `tokens.bin`).
- `model.h` no depende del tokenizador. Solo conoce ids enteros.
- `train.cpp` y `generate.cpp` son los que unen ambos mundos.

### Contrato entre programas

Los programas **solo se comunican por archivos** en `dataset/saves/`:

- `./train` y `./generate` fallan con un mensaje claro si falta el tokenizador (`vocab.txt` / `merges.txt`) o los datos (`tokens.bin` / `weights.bin`).
- `weights.bin` depende de **dos cosas**: los hiperparámetros de `model.h` y el tamaño del vocabulario. Si algo cambia, el tamaño del archivo deja de coincidir y se ignora (`weights.bin no coincide con este modelo, se ignora`).

---

## Dataset

`dataset/convert_dataset.py` genera `dataset/dataset_entrenamiento.txt` a partir de [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2):

1. **Saludos inyectados**: 6 pares (hola, hello, buenos días, cómo estás…) repetidos 150 veces, para que el modelo aprenda a saludar con prioridad.
2. **Conversaciones de OASST2**: se queda con mensajes en `es` y `en`, y con pares *prompter → assistant* **cortos** (menos de 300 caracteres entre pregunta y respuesta) y **sin código ni links** (se descartan textos con `|`, `` ``` ``, `http`, `import `, `def `, `{`, `}`, `___`, `---`).

Formato de cada ejemplo:

```text
<|user|>
hola
<|assistant|>
¡Hola! ¿En qué puedo ayudarte hoy?
<|endoftext|>

```

`<|user|>`, `<|assistant|>` y `<|endoftext|>` **no son tokens especiales**: son texto común que el BPE aprende a fusionar en pocos tokens.

---

## Tokenizador (BPE)

Implementado en `src/tokenizer.h` (estructura `Tokenizer`) y entrenado en `src/tokenization.cpp`.

**Vocabulario**: 256 tokens base (un byte cada uno) + hasta 4000 *merges* → alrededor de **4256 tokens**. El entrenamiento corta antes si el par más frecuente aparece menos de 2 veces.

**Pre-tokenización**: el texto se parte en "palabras" en cada espacio o salto de línea, y el separador queda pegado al inicio de la palabra siguiente (como GPT-2). Los merges nunca cruzan entre palabras.

**Entrenamiento del BPE**:

1. Se toma una muestra de ~5 MB del dataset (bloques de 100 KB equiespaciados) para que sea rápido.
2. Se cuentan las palabras únicas con su frecuencia, y para cada par de símbolos adyacentes su frecuencia total y en qué palabras aparece.
3. En cada iteración se fusiona el par más frecuente y **solo se actualizan las palabras afectadas**.

**Codificación**: para cada palabra se aplican los merges por orden de prioridad (rank más bajo primero) hasta que no quede ninguno aplicable. Hay una caché por palabra, y el dataset completo se parte en bloques de ~1 MB que se codifican en paralelo con OpenMP.

**Persistencia**:

| Archivo | Formato |
|---|---|
| `vocab.txt` | un token por línea (`\n`, `\r`, `\t` y `\` escapados) |
| `merges.txt` | `token_a<TAB>token_b` por línea, en orden de prioridad |
| `tokens.bin` | ids como `uint16` crudo (por eso el vocabulario debe ser menor a 65536) |

`./tokenization` hace un chequeo de ida y vuelta (`roundtrip OK`) y muestra el ratio de compresión (bytes por token).

> Si ya existen `vocab.txt` y `merges.txt`, `./tokenization` **los reutiliza** y no reentrena el BPE. Para reentrenarlo, borrá esos dos archivos (y `weights.bin`, porque cambia el vocabulario).

---

## Arquitectura del modelo

Todo vive en `src/model.h`.

### Hiperparámetros por defecto

| Parámetro | Valor | Dónde |
|---|---|---|
| `D_MODEL` (dimensión) | 128 | `model.h` |
| `N_HEADS` (cabezas) | 4 (`d_k` = 32) | `model.h` |
| `N_LAYERS` (bloques) | 4 | `model.h` |
| `CONTEXT` (largo máximo) | 256 tokens | `model.h` |
| Expansión del feed-forward | ×4 (512) | `FeedForwardNetwork` |
| Parámetros totales | ≈ 1.9 M (con vocabulario de 4256) | — |

### Flujo general

```mermaid
flowchart TB
    IDS["ids de tokens (T)"] --> TE["Embedding de tokens"]
    IDS --> PE["Embedding de posición (aprendido)"]
    TE --> SUM(("+"))
    PE --> SUM
    SUM --> BLK["N_LAYERS × TransformerBlock"]
    BLK --> LNF["Normalización final"]
    LNF --> HEAD["Linear d → V"]
    HEAD --> LOG["logits (T × V)"]
```

No hay *weight tying*: el embedding de tokens y la capa de salida (`head`) son matrices distintas.

### Bloque Transformer (pre-norm)

```mermaid
flowchart TB
    X["x"] --> LN1["Norm 1"] --> MHA["Atención multi-cabeza causal"] --> ADD1(("+"))
    X --> ADD1
    ADD1 --> LN2["Norm 2"] --> FFN["Feed-forward"] --> ADD2(("+"))
    ADD1 --> ADD2
    ADD2 --> Y["y"]
```

$$
h = x + \mathrm{MHA}\big(\mathrm{LN}_1(x)\big), \qquad y = h + \mathrm{FFN}\big(\mathrm{LN}_2(h)\big)
$$

### Componentes

| Estructura | Qué hace |
|---|---|
| `Tensor2D` | matriz row-major de `float` |
| `Embedding` | tabla de búsqueda `V × d` (tokens) y `T_max × d` (posiciones) |
| `Normalization` | LayerNorm con `gamma` y `beta` aprendidos (ε = 1e-5) |
| `MultiHeadSelfAttention` | Q, K, V en **un solo GEMM**, atención por cabeza con strides de BLAS (sin copiar ni reordenar cabezas), máscara causal |
| `Linear` | `x·W + b` |
| `ReLU` | activación del feed-forward |
| `FeedForwardNetwork` | `Linear(d→4d)` → ReLU → `Linear(4d→d)` |
| `TransformerBlock` | un bloque pre-norm con conexiones residuales |
| `GPT` | embeddings + bloques + norma final + cabeza de salida |
| `Adam` | optimizador con recorte de gradiente |

### Matemática principal

**Atención causal** (`M` es la máscara: `-∞` por encima de la diagonal):

$$
\mathrm{Attn}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}+M\right)V,\qquad d_k=\frac{d}{h}
$$

**Normalización**:

$$
\hat{x}=\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}},\qquad y=\gamma\odot\hat{x}+\beta
$$

**Feed-forward**:

$$
\mathrm{FFN}(x)=\max(0, xW_1+b_1) W_2+b_2
$$

**Pérdida** (cross-entropy, softmax fusionado con su gradiente para evitar copias):

$$
\mathcal{L}=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta\left(y_t \mid x_{\le t}\right)
$$

### Inicialización

Pesos `~ N(0, 0.02²)`, biases en 0, `gamma = 1`, `beta = 0`.

### Backpropagation

No hay autograd: cada módulo guarda en caché lo que necesita en el forward y tiene un `backward()` escrito a mano. `GPT::loss_and_backward` recorre la red al revés: cabeza → norma final → bloques (del último al primero) → embeddings. Los gradientes se **acumulan** en cada parámetro (`+=`) hasta que el optimizador los consume y los pone en cero.

---

## Entrenamiento

Código en `src/train.cpp`.

**Datos**: `tokens.bin` se divide 90 % entrenamiento / 10 % validación. Cada muestra es una ventana aleatoria de `CONTEXT` tokens; el objetivo es el mismo texto desplazado un token.

**Paralelismo (data-parallel)**:

```text
batch de 32 secuencias
   ├─ hilo 0 → réplica 0 → secuencias 0, 4, 8, ...   ─┐
   ├─ hilo 1 → réplica 1 → secuencias 1, 5, 9, ...    │  forward + backward
   ├─ hilo 2 → réplica 2 → secuencias 2, 6, 10, ...   │  (gradientes escalados por 1/batch)
   └─ hilo 3 → réplica 3 → secuencias 3, 7, 11, ...  ─┘
              │
              ▼
   se suman los gradientes de las réplicas en la 0 → Adam.step()
              │
              ▼
   se copian los pesos actualizados a las demás réplicas
```

El número de réplicas es `min(4, hilos disponibles)`. Con `OPENBLAS_NUM_THREADS=1` cada réplica usa BLAS en un solo hilo y el paralelismo lo da OpenMP.

**Optimizador**: Adam (β₁ = 0.9, β₂ = 0.999, ε = 1e-8), sin weight decay. Antes de cada paso se recorta la norma global del gradiente:

$$
g \leftarrow g\cdot\min\left(1,\ \frac{c}{\lVert g\rVert_2}\right),\quad c=1
$$

$$
m\leftarrow\beta_1 m+(1-\beta_1) g,\qquad v\leftarrow\beta_2 v+(1-\beta_2) g^2,\qquad
w\leftarrow w-\eta \frac{m/(1-\beta_1^{t})}{\sqrt{v/(1-\beta_2^{t})}+\varepsilon}
$$

**Learning rate** (`lr_at`): warmup lineal durante `W = 200` pasos y luego decaimiento coseno hasta el final (`S = 8000` pasos), de `η_max = 3e-3` a `η_min = 3e-4`:

Durante el warmup (`s < W`):

$$
\eta(s)=\eta_{\max}\dfrac{s}{W}
$$

Después del warmup (`s ≥ W`), decaimiento coseno:

$$
\eta(s)=\eta_{\min}+\dfrac{1}{2}\left(\eta_{\max}-\eta_{\min}\right)\left(1+\cos\left(\pi\dfrac{s-W}{S-W}\right)\right)
$$

**Qué imprime**:

- cada 50 pasos: `step`, `loss` y `tokens/s`
- cada 500 pasos: loss de validación (promedio de 20 ventanas), guarda `weights.bin` y genera 150 tokens de muestra

Parámetros de entrenamiento (`batch = 32`, `steps = 8000`) se cambian al principio de `main()` en `src/train.cpp`.

---

## Generación

Código en `src/generate.cpp` (el muestreo vive en `model.h`).

1. Tu texto se envuelve como `<|user|>\n{texto}\n<|assistant|>\n`.
2. Se tokeniza y se generan hasta `n_new = 200` tokens, uno a uno: forward sobre los últimos `CONTEXT` tokens → logits del último → muestreo.
3. La respuesta se corta en el primer `<|endoftext|>` o `<|user|>` que aparezca.

**Muestreo**: con temperatura `τ` y top-k (se descartan todos los logits fuera de los `k` mayores):

$$
p_i=\frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}
$$

Valores por defecto: `temperature = 0.6`, `top_k = 20`, `n_new = 200`. Con `τ ≈ 0` es *greedy* (siempre el token más probable).

---

## Archivos generados

Todos en `dataset/saves/` (están en el `.gitignore`):

| Archivo | Lo crea | Lo usan | Contenido |
|---|---|---|---|
| `vocab.txt` | `tokenization` | `train`, `generate` | vocabulario, un token por línea |
| `merges.txt` | `tokenization` | `train`, `generate` | reglas BPE ordenadas |
| `tokens.bin` | `tokenization` | `train` | dataset tokenizado (`uint16`) |
| `weights.bin` | `train` | `train`, `generate` | `float32` crudo de todos los parámetros, sin cabecera |

El orden de los parámetros en `weights.bin` es el de `GPT::collect`: embedding de tokens, embedding de posición, cada bloque (norma 1, norma 2, atención `Wqkv`/`Wo`, FFN), norma final y cabeza.

---

## Cambiar el tamaño del modelo

1. Editá `D_MODEL`, `N_HEADS`, `N_LAYERS` o `CONTEXT` en `src/model.h` (`D_MODEL` debe ser divisible por `N_HEADS`).
2. Recompilá: `make`.
3. Borrá o renombrá `dataset/saves/weights.bin`.
4. Volvé a entrenar con `./train`.

Para cambiar el vocabulario: modificá el número de merges en `src/tokenization.cpp` (`BPE(words, tok.vocabulary, 4000)`), borrá `vocab.txt`, `merges.txt` y `weights.bin`, y repetí desde `./tokenization`.

---

## Problemas frecuentes

| Síntoma | Causa / solución |
|---|---|
| `falta el tokenizador: corre primero ./tokenization` | todavía no generaste `vocab.txt` / `merges.txt` |
| `falta tokens.bin` | corré `./tokenization` |
| `falta weights.bin: entrena primero con ./train` | `generate` necesita al menos un guardado de `train` (se guarda cada 500 pasos) |
| `weights.bin no coincide con este modelo, se ignora` | cambiaste hiperparámetros o vocabulario; borrá `weights.bin` |
| `error en abrir el archivo 'dataset/dataset_entrenamiento.txt'` | corré `python dataset/convert_dataset.py` desde la raíz |
| `cblas.h: No such file or directory` | instalá OpenBLAS o ajustá el `#include` de `src/model.h` |
| `./train` va lento | revisá que `OPENBLAS_NUM_THREADS=1` y `OMP_NUM_THREADS` estén seteados como en el comando de arriba |

---

## Limitaciones e ideas

- Es un modelo **muy chico** (~1.9 M de parámetros): sirve para aprender y experimentar, no esperes respuestas largas ni coherentes en temas complejos.
- La generación **no usa KV-cache**: en cada token se recalcula el forward de toda la ventana.
- `generate` siempre produce `n_new` tokens y recién después corta en `<|endoftext|>`.
- Ideas: KV-cache, weight tying, GELU en lugar de ReLU, weight decay (AdamW), guardar el estado de Adam para retomar el entrenamiento exacto, y un dataset más grande.

---

## Créditos

- Dataset: [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) (Apache 2.0).
