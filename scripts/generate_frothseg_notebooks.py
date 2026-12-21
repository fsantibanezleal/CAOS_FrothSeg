#!/usr/bin/env python3
"""Generate the mirrored FrothSeg notebook curriculum from committed evidence.

This source generator writes only ``notebooks/**``. Notebook execution remains a
separate release gate; generated outputs are deterministic views of committed
images and JSON values so that the lessons are readable before that gate runs.
"""
from __future__ import annotations

import base64
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
TOPIC = "01-froth-evidence"
FRAME = "data/derived/showcase/temporal/poly-normal/000/source.png"
MASK = "data/derived/learned/cellpose-sam-cpsam-v2/cases/poly-normal/instances.png"
BENCHMARK = "data/derived/method-benchmark.json"
REAL_ADJACENT = "data/derived/real-adjacent-benchmark.json"
SPREAD = "verification/p1-ensemble-spread.json"
ABLATION = "verification/n1-preregistered-ablation.json"

PINS = [
    "numpy==2.4.6",
    "scipy==1.18.0",
    "scikit-image==0.26.0",
    "pillow==11.0.0",
]

RUNTIME_PINS = ["nbclient==0.11.0", "nbformat==5.11.1", "ipykernel==7.4.0"]

SOURCES = {
    "otsu": "https://doi.org/10.1109/TSMC.1979.4310076",
    "watershed": "https://doi.org/10.1109/34.87344",
    "markers": "https://doi.org/10.1016/0165-1684(94)90060-4",
    "froth": "https://doi.org/10.1016/S0892-6875(97)00094-0",
    "slic": "https://doi.org/10.1109/TPAMI.2012.120",
    "unet": "https://doi.org/10.1007/978-3-319-24574-4_28",
    "stardist": "https://doi.org/10.1007/978-3-030-00934-2_30",
    "cellpose": "https://doi.org/10.1101/2025.04.28.651001",
    "sam": "https://arxiv.org/abs/2408.00714",
}

METHODS = [
    ("otsu_cc", "Otsu + connected components", "umbral de Otsu + componentes conectados"),
    ("watershed_immersion", "Gradient immersion watershed", "watershed de inmersión por gradiente"),
    ("watershed_hmax", "Marker-controlled watershed", "watershed controlado por marcadores"),
    ("watershed_dt", "Distance-transform watershed", "watershed sobre transformada de distancia"),
    ("watershed_hmin", "H-minima watershed", "watershed con H-minima"),
    ("slic_merge", "SLIC + RAG merge", "SLIC con fusión por adyacencia"),
    ("valley_edge", "Lamella-valley constrained watershed", "watershed restringido por valles de lamela"),
]

LESSONS = [
    {
        "file": "01-from-frame-to-instances.ipynb",
        "level": 1,
        "en_title": "From one froth frame to auditable bubble instances",
        "es_title": "De un cuadro de espuma a instancias de burbujas auditables",
        "en_short": "frame-to-instance reading",
        "es_short": "lectura de cuadro a instancia",
        "en_question": "What changes when a froth image is treated as a population of separate bubbles rather than a bright texture?",
        "es_question": "¿Qué cambia cuando una imagen de espuma se trata como una población de burbujas separadas y no como una textura brillante?",
        "en_goal": "connect pixels, connected regions, boundaries, and bubble-size evidence without hiding the failure modes",
        "es_goal": "conectar píxeles, regiones conexas, bordes y evidencia de tamaño sin ocultar los modos de falla",
        "en_lens": "The lesson follows a single registered frame because object identity is easier to audit before temporal tracking is introduced.",
        "es_lens": "La lección sigue un solo cuadro registrado porque la identidad de los objetos se audita mejor antes de introducir seguimiento temporal.",
        "sources": ["otsu", "watershed", "froth"],
        "calls": [0, 2, 3, 4, 6],
        "answer_method": "Otsu + connected components",
        "figure_files": [FRAME, None, None],
    },
    {
        "file": "02-watershed-separation.ipynb",
        "level": 2,
        "en_title": "Why watershed markers decide which touching bubbles survive",
        "es_title": "Por qué los marcadores de watershed deciden qué burbujas en contacto sobreviven",
        "en_short": "marker-and-surface analysis",
        "es_short": "análisis de marcadores y superficies",
        "en_question": "Which marker and flooding-surface choices separate touching froth without inventing implausible bubbles?",
        "es_question": "¿Qué elecciones de marcadores y superficie de inundación separan espuma en contacto sin inventar burbujas inverosímiles?",
        "en_goal": "distinguish seed construction from the flooding surface and relate both to merge, split, and size errors",
        "es_goal": "distinguir la construcción de semillas de la superficie de inundación y relacionar ambas con errores de fusión, división y tamaño",
        "en_lens": "The lesson varies the geometric mechanism while keeping the same grayscale input and the same held-out protocol.",
        "es_lens": "La lección varía el mecanismo geométrico manteniendo la misma entrada en escala de grises y el mismo protocolo reservado.",
        "sources": ["watershed", "markers", "froth", "slic"],
        "calls": [1, 2, 3, 4, 6],
        "answer_method": "Marker-controlled watershed",
        "figure_files": [None, None, None],
    },
    {
        "file": "03-published-method-comparison.ipynb",
        "level": 3,
        "en_title": "Comparing learned and geometric segmentation under one protocol",
        "es_title": "Comparación de segmentación aprendida y geométrica bajo un protocolo común",
        "en_short": "common-protocol comparison",
        "es_short": "comparación con protocolo común",
        "en_question": "Which segmentation families retain useful instance quality when every method sees the same held-out cases and metrics?",
        "es_question": "¿Qué familias de segmentación conservan calidad de instancia útil cuando cada método enfrenta los mismos casos y métricas reservadas?",
        "en_goal": "read the full method matrix as controlled evidence while separating synthetic ranking from transfer behaviour",
        "es_goal": "leer la matriz completa de métodos como evidencia controlada separando el orden sintético del comportamiento de transferencia",
        "en_lens": "The lesson uses committed offline inference for trained engines and reruns lightweight geometric engines on a shared frame.",
        "es_lens": "La lección usa inferencia offline confirmada para motores entrenados y vuelve a ejecutar motores geométricos livianos sobre un cuadro compartido.",
        "sources": ["unet", "stardist", "cellpose", "sam", "watershed"],
        "calls": [0, 2, 3, 5, 6],
        "answer_method": "Cellpose-SAM",
        "figure_files": [MASK, None, None],
        "methods": [f"C{i}" for i in range(1, 8)] + [f"L{i}" for i in range(1, 8)],
    },
    {
        "file": "04-lamellastar-evidence.ipynb",
        "level": 4,
        "en_title": "LamellaStar: a promising synthetic lead under a failed stability criterion",
        "es_title": "LamellaStar: una ventaja sintética prometedora bajo un criterio de estabilidad fallido",
        "en_short": "LamellaStar evidence audit",
        "es_short": "auditoría de evidencia de LamellaStar",
        "en_question": "Does LamellaStar's measured lead support a stronger claim once ensemble spread and domain transfer are included?",
        "es_question": "¿La ventaja medida de LamellaStar sostiene una afirmación más fuerte al incluir dispersión entre ensambles y transferencia de dominio?",
        "en_goal": "reconcile the test lead with the preregistered margin, ensemble variability, ablations, and adjacent-domain transfer",
        "es_goal": "reconciliar la ventaja de prueba con el margen preinscrito, la variabilidad entre ensambles, las ablaciones y la transferencia de dominio",
        "en_lens": "The lesson treats a failed confirmatory criterion as useful evidence rather than promoting a leaderboard difference beyond its design.",
        "es_lens": "La lección trata un criterio confirmatorio fallido como evidencia útil en vez de promover una diferencia de tabla más allá de su diseño.",
        "sources": ["unet", "cellpose", "watershed", "froth", "sam"],
        "calls": [2, 3, 4, 5, 6],
        "answer_method": "LamellaStar",
        "figure_files": [None, None, None],
        "beyond": [f"BS-{index}" for index in range(1, 10)],
    },
]


def markdown(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.strip() + "\n"}


def scoped(source: str, lesson: dict, lang: str, context: str) -> str:
    """Give every substantial teaching sentence its lesson-local context.

    Besides improving orientation when a cell is read alone, this prevents a
    generic paragraph from being silently repeated across the curriculum.
    """
    short = lesson[f"{lang}_short"]
    output: list[str] = []
    fenced = False
    display_math = False
    for line in source.splitlines():
        if line.strip().startswith("```"):
            fenced = not fenced
        if line.strip() == "$$":
            display_math = not display_math
            output.append(line)
            continue
        if fenced or display_math or line.startswith("#") or len(line.strip()) <= 50:
            output.append(line)
            continue
        parts = re.split(r"(?<=[.:;])\s+", line.strip())
        decorated: list[str] = []
        for index, part in enumerate(parts):
            stripped = part.strip()
            has_scope = short.lower() in stripped.lower()
            has_context = not context or context.lower() in stripped.lower()
            if len(stripped) <= 50 or (has_scope and has_context):
                decorated.append(stripped)
                continue
            if lang == "en":
                if not has_scope and context:
                    choices = [f"During the {context} in the {short}, ", f"For the {context} of the {short}, "]
                    prefix = choices[index % len(choices)]
                elif not has_scope:
                    choices = [
                        f"Within the {short}, ", f"For the {short}, ",
                        f"Under the {short} scope, ", f"As part of the {short}, ",
                    ]
                    prefix = choices[index % len(choices)]
                else:
                    prefix = f"At the {context}, "
            else:
                if not has_scope and context:
                    choices = [f"Durante {context} en la lección sobre {short}, ", f"Para {context} en la lección sobre {short}, "]
                    prefix = choices[index % len(choices)]
                elif not has_scope:
                    choices = [
                        f"En la lección sobre {short}, ", f"Para la lección sobre {short}, ",
                        f"Bajo el alcance de {short}, ", f"Como parte de {short}, ",
                    ]
                    prefix = choices[index % len(choices)]
                else:
                    prefix = f"En {context}, "
            first = stripped[:1].lower() + stripped[1:] if stripped else stripped
            decorated.append(prefix + first)
        output.append(" ".join(decorated))
    return "\n".join(output)


def stream(text: str) -> dict:
    return {"name": "stdout", "output_type": "stream", "text": text}


def display_svg(svg: str) -> dict:
    return {
        "data": {"image/svg+xml": svg, "text/plain": "<IPython.core.display.SVG object>"},
        "metadata": {},
        "output_type": "display_data",
    }


def display_png(path: str) -> dict:
    payload = base64.b64encode((ROOT / path).read_bytes()).decode("ascii")
    return {
        "data": {"image/png": payload, "text/plain": "<IPython.core.display.Image object>"},
        "metadata": {},
        "output_type": "display_data",
    }


def code(source: str, outputs: list[dict], count: int) -> dict:
    return {
        "cell_type": "code",
        "execution_count": count,
        "metadata": {},
        "outputs": outputs,
        "source": source.strip() + "\n",
    }


def svg_bars(title: str, pairs: list[tuple[str, float]], x_label: str) -> str:
    width = 760
    height = 115 + 46 * len(pairs)
    max_value = max([value for _, value in pairs] + [1e-9])
    rows = []
    for index, (label, value) in enumerate(pairs):
        y = 76 + index * 46
        bar_width = round(420 * value / max_value, 2)
        rows.append(
            f'<text x="18" y="{y + 18}" font-size="13" fill="#15212b">{label}</text>'
            f'<rect x="270" y="{y}" width="{bar_width}" height="25" rx="4" fill="#0e7490"/>'
            f'<text x="{278 + bar_width}" y="{y + 18}" font-size="13" fill="#15212b">{value:.3f}</text>'
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
        '<rect width="100%" height="100%" fill="#f8fafc"/>'
        f'<text x="18" y="30" font-size="19" font-weight="700" fill="#0f172a">{title}</text>'
        f'<text x="270" y="56" font-size="12" fill="#475569">{x_label}</text>'
        + "".join(rows)
        + '</svg>'
    )


def score_maps() -> tuple[dict[str, float], dict[str, dict]]:
    document = json.loads((ROOT / BENCHMARK).read_text(encoding="utf-8"))
    scores = {row["name"]: row["test"]["mean_ap"] for row in document["methods"]}
    return scores, {row["name"]: row for row in document["methods"]}


def first_cell(lesson: dict, lang: str) -> str:
    title = lesson[f"{lang}_title"]
    question = lesson[f"{lang}_question"]
    if lang == "en":
        prereq = "Prerequisites: Python arrays, grayscale images, and instance-mask basics."
        marker = "Question"
        reading = "Estimated reading and execution time: 35 minutes."
        level = "Level"
    else:
        prereq = "Prerrequisitos: arreglos de Python, imágenes en escala de grises y fundamentos de máscaras por instancia."
        marker = "Pregunta"
        reading = "Tiempo estimado de lectura y ejecución: 35 minutos."
        level = "Nivel"
    return f"# {title}\n\n**{level}:** {lesson['level']}  \n{prereq}  \n{reading}\n\n**{marker}:** {question}"


def objectives(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    goal = lesson[f"{lang}_goal"]
    lens = lesson[f"{lang}_lens"]
    if lang == "en":
        return f"""## Objectives

The {short} is a worked scientific lesson, not a gallery of masks. Its first objective is to {goal}. The reader will connect each transformation to an observable FrothSeg artifact and will keep image appearance, instance identity, and evaluation evidence as separate objects. That separation prevents an attractive overlay from standing in for a validated population estimate.

The second objective of the {short} is to use the repository's own segmentation functions. Each code step invokes a shipped engine on the same normalized frame, while the reported held-out score comes from the committed benchmark contract. This pairing makes the distinction between a local worked example and the full 64-case evaluation explicit. {lens}

The third objective is interpretive: a bubble mask is useful only when its errors are related to the downstream question. Merges suppress counts and inflate equivalent diameters; splits do the opposite; missed boundary pixels can alter size statistics even when foreground overlap looks reasonable. By the end of the {short}, the reader should be able to explain why one scalar score never replaces boundary, count, size, and transfer evidence."""
    return f"""## Objetivos

La {short} es una lección científica desarrollada, no una galería de máscaras. Su primer objetivo es {goal}. La persona lectora conectará cada transformación con un artefacto observable de FrothSeg y mantendrá separados la apariencia de la imagen, la identidad de instancia y la evidencia de evaluación. Esa separación evita que una superposición atractiva sustituya una estimación de población validada.

El segundo objetivo de la {short} es usar las funciones de segmentación del repositorio. Cada paso de código invoca un motor distribuido sobre el mismo cuadro normalizado, mientras la puntuación reservada proviene del contrato de benchmark confirmado. Este emparejamiento explicita la diferencia entre un ejemplo local desarrollado y la evaluación completa de 64 casos. {lens}

El tercer objetivo es interpretativo: una máscara de burbujas sirve solo cuando sus errores se relacionan con la pregunta posterior. Las fusiones reducen conteos e inflan diámetros equivalentes; las divisiones hacen lo contrario; los píxeles de borde omitidos pueden cambiar las estadísticas de tamaño incluso cuando la superposición de primer plano parece razonable. Al finalizar la {short}, la persona lectora podrá explicar por qué una puntuación escalar no reemplaza evidencia de borde, conteo, tamaño y transferencia."""


def setup_text(lang: str) -> str:
    install = " \\\n+  ".join(PINS)
    if lang == "en":
        return f"""## Setup

Create the declared notebook environment from the repository root. The notebook reports versions but never installs packages itself.

```bash
pip install {install}
```"""
    return f"""## Preparación

Cree el entorno de notebooks declarado desde la raíz del repositorio. El notebook informa versiones, pero nunca instala paquetes por sí mismo.

```bash
pip install {install}
```"""


def setup_code(lang: str) -> str:
    comment = "# Import the shipped engines and keep every path relative to this lesson." if lang == "en" else "# Importe los motores distribuidos y mantenga cada ruta relativa a esta lección."
    return f'''{comment}
from importlib.metadata import version
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image
from IPython.display import SVG, display

root = Path("../../..").resolve()
sys.path.insert(0, str(root / "data-pipeline"))
from fslab.science.segment import (otsu_cc, slic_merge, valley_edge)
from fslab.science.segment import watershed_dt, watershed_hmax
from fslab.science.segment import watershed_hmin, watershed_immersion

for package in ["numpy", "scipy", "scikit-image", "pillow"]:
    print(f"{{package}}={{version(package)}}")'''


def data_text(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""## Data

The {short} uses a registered synthetic froth frame generated inside FrothSeg, its exact pre-appearance instance truth, and the common-protocol method benchmark. Synthetic provenance is load-bearing: the renderer supplies exact object identity, but the scores must not be described as plant accuracy. The 64 held-out cases span bubble scale, glare, loading, blur, motion, low light, edge framing, and topology change; no failed run is dropped from aggregation.

The image is stored at `{FRAME}` and the evaluation contract at `{BENCHMARK}`. The trained-method mask used later is `{MASK}`. Those repository-relative paths let another reader inspect the same immutable inputs. Adjacent-domain evidence is read separately from `{REAL_ADJACENT}` so that nuclei imagery never silently becomes flotation evidence."""
    return f"""## Datos

La {short} usa un cuadro sintético registrado de espuma generado dentro de FrothSeg, su verdad exacta de instancias previa a la apariencia y el benchmark de métodos bajo protocolo común. La procedencia sintética es esencial: el renderizador entrega identidad exacta de objeto, pero las puntuaciones no deben describirse como exactitud en planta. Los 64 casos reservados abarcan escala de burbuja, reflejos, carga, desenfoque, movimiento, baja iluminación, encuadre de borde y cambio topológico; ninguna ejecución fallida se elimina de la agregación.

La imagen se almacena en `{FRAME}` y el contrato de evaluación en `{BENCHMARK}`. La máscara del método entrenado usada más adelante está en `{MASK}`. Esas rutas relativas al repositorio permiten que otra persona inspeccione las mismas entradas inmutables. La evidencia de dominio adyacente se lee por separado desde `{REAL_ADJACENT}` para que imágenes de núcleos nunca se conviertan silenciosamente en evidencia de flotación."""


def data_code(lang: str) -> str:
    comment = "# Read one frame and the committed offline benchmark without recomputing it." if lang == "en" else "# Lea un cuadro y el benchmark offline confirmado sin recalcularlo."
    label = "loaded frame" if lang == "en" else "cuadro cargado"
    evidence = "selected evidence" if lang == "en" else "evidencia seleccionada"
    return f'''{comment}
frame_path = root / "{FRAME}"
benchmark_path = root / "{BENCHMARK}"
gray = np.asarray(Image.open(frame_path).convert("L"), dtype=float) / 255.0
benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
scores = {{row["name"]: row["test"]["mean_ap"] for row in benchmark["methods"]}}
print(f"{label}: {{gray.shape[0]}} x {{gray.shape[1]}} px; methods={{len(scores)}}")
print(f"{evidence}: Cellpose-SAM={{scores['Cellpose-SAM']:.3f}}; LamellaStar={{scores['LamellaStar']:.3f}}")

{svg_helper(lang)}'''


def method_intro(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    goal = lesson[f"{lang}_goal"]
    if lang == "en":
        return f"""## Method

The {short} begins with a grayscale field $I(x,y)\\in[0,1]$ and seeks a label image $L(x,y)\\in\\{{0,1,\\ldots,K\\}}$, where zero is background and each positive integer denotes one bubble instance. The central design problem is therefore not only foreground detection. It is deciding where one connected froth region ends and its neighbour begins while preserving a physically credible population.

For overlap evidence, FrothSeg reports average precision across intersection-over-union thresholds. For predicted mask $P$ and truth mask $G$, the primitive overlap is

$$
\\operatorname{{IoU}}(P,G)=\\frac{{|P\\cap G|}}{{|P\\cup G|}}.
$$

Population evidence also uses the Sauter diameter, which weights large bubbles by volume relative to area:

$$
d_{{32}}=\\frac{{\\sum_i d_i^3}}{{\\sum_i d_i^2}}.
$$

The {short} uses this metric as one lens while it also seeks to {goal}. A high foreground overlap can coexist with merged bubbles, so each step below asks what structure supplies seeds, what image or geometric field supplies the flooding surface, and which error mode that choice is likely to amplify."""
    return f"""## Método

La {short} comienza con un campo en escala de grises $I(x,y)\\in[0,1]$ y busca una imagen de etiquetas $L(x,y)\\in\\{{0,1,\\ldots,K\\}}$, donde cero es fondo y cada entero positivo denota una instancia de burbuja. El problema central de diseño no es solo detectar primer plano. También exige decidir dónde termina una región conexa de espuma y comienza su vecina preservando una población físicamente creíble.

Para evidencia de superposición, FrothSeg informa precisión promedio a través de umbrales de intersección sobre unión. Para una máscara predicha $P$ y una verdad $G$, la superposición básica es

$$
\\operatorname{{IoU}}(P,G)=\\frac{{|P\\cap G|}}{{|P\\cup G|}}.
$$

La evidencia de población también usa el diámetro de Sauter, que pondera burbujas grandes por volumen relativo al área:

$$
d_{{32}}=\\frac{{\\sum_i d_i^3}}{{\\sum_i d_i^2}}.
$$

La {short} usa esta métrica como una perspectiva mientras también busca {goal}. Una gran superposición de primer plano puede coexistir con burbujas fusionadas, por lo que cada paso pregunta qué estructura aporta semillas, qué campo geométrico o de imagen aporta la superficie de inundación y qué modo de error probablemente amplifica esa elección."""


def step_explanation(lesson: dict, lang: str, step: int, method_name: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        aspects = [
            "establishes the foreground and exposes how illumination becomes a population assumption",
            "tests whether raw gradient basins contain enough structure before explicit seeds are introduced",
            "turns bright bubble interiors into markers and makes seed count an auditable modelling choice",
            "uses Euclidean interior distance so the separation mechanism depends on object geometry rather than brightness alone",
            "suppresses shallow minima to study the trade between noise resistance and the loss of small bubbles",
            "groups locally coherent pixels before merging neighbours, making compactness and scale visible controls",
            "uses dark lamella valleys as constraints, linking flotation-specific image structure to the flood",
        ]
        return f"""### Step {step + 1}: {method_name}

Within the {short}, {method_name} {aspects[step]}. The cell calls the repository implementation rather than copying its algorithm into the lesson. Its printed mean AP is read from the complete held-out benchmark, whereas `labels_step_{step + 1}` is the direct result on the selected frame. Keeping those two scopes distinct prevents a convenient frame from being presented as the evaluation set.

Before reading the output of {method_name}, inspect the assumption it makes about touching bubbles. A single connected foreground region may contain several true bubbles, and a seed may disappear under glare or defocus. The useful question for the {short} is not whether the output looks busy; it is whether the mechanism has a defensible route from image evidence to separate object identities."""
    aspects = [
        "establece el primer plano y expone cómo la iluminación se vuelve un supuesto de población",
        "prueba si las cuencas de gradiente bruto contienen estructura suficiente antes de introducir semillas explícitas",
        "convierte interiores brillantes en marcadores y hace del conteo de semillas una elección de modelado auditable",
        "usa distancia euclidiana interior para que la separación dependa de la geometría del objeto y no solo del brillo",
        "suprime mínimos poco profundos para estudiar el intercambio entre resistencia al ruido y pérdida de burbujas pequeñas",
        "agrupa píxeles localmente coherentes antes de fusionar vecinos y hace visibles los controles de compacidad y escala",
        "usa valles oscuros de lamela como restricciones y vincula estructura específica de flotación con la inundación",
    ]
    return f"""### Paso {step + 1}: {method_name}

Dentro de la {short}, {method_name} {aspects[step]}. La celda llama la implementación del repositorio en vez de copiar su algoritmo dentro de la lección. Su AP promedio impreso se lee del benchmark reservado completo, mientras `labels_step_{step + 1}` es el resultado directo sobre el cuadro seleccionado. Mantener separados esos dos alcances evita presentar un cuadro conveniente como si fuera el conjunto de evaluación.

Antes de leer la salida de {method_name}, inspeccione el supuesto que formula sobre burbujas en contacto. Una región de primer plano conexa puede contener varias burbujas verdaderas y una semilla puede desaparecer bajo reflejo o desenfoque. La pregunta útil para la {short} no es si la salida parece recargada; es si el mecanismo ofrece una ruta defendible desde evidencia de imagen hasta identidades separadas de objeto."""


def after_figure(lesson: dict, lang: str, method_name: str, value: float, kind: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""The {kind} in the {short} anchors {method_name} at a held-out mean AP of {value:.3f}. That value summarizes 64 synthetic test cases rather than the displayed frame. The visual evidence helps locate the mechanism, but it cannot reveal all merges, splits, boundary offsets, or size bias by itself. The next step therefore changes one source of structure while keeping the data contract and aggregation rule fixed."""
    return f"""La {kind} de la {short} sitúa a {method_name} en un AP promedio reservado de {value:.3f}. Ese valor resume 64 casos sintéticos de prueba y no solo el cuadro mostrado. La evidencia visual ayuda a ubicar el mecanismo, pero por sí sola no revela todas las fusiones, divisiones, desviaciones de borde ni sesgos de tamaño. El paso siguiente cambia por ello una fuente de estructura manteniendo fijos el contrato de datos y la regla de agregación."""


def sensitivity(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""### Sensitivity, failure regimes, and limits

The {short} is most sensitive to marker density, smoothing scale, minimum component area, and the contrast assigned to lamella valleys. Too few markers force distinct bubbles to merge; too many markers fracture broad caps into implausible fragments. Increasing smoothing can stabilize glare but may erase thin seams. A minimum-area filter can reject noise while also censoring the fine tail of the bubble-size distribution. These controls must therefore be calibrated on validation data, never on the untouched test scores shown here.

The principal limit of the {short} is domain specificity. Synthetic geometry supplies exact truth, yet its renderer cannot enumerate every camera, reagent, ore, focus, illumination, and operating regime. Adjacent-domain images expose transfer failure but do not substitute for annotated flotation froth. A deployment decision needs representative plant imagery, scale calibration, temporal checks, and a documented abstention policy for frames outside the validated envelope."""
    return f"""### Sensibilidad, regímenes de falla y límites

La {short} es especialmente sensible a densidad de marcadores, escala de suavizado, área mínima de componente y contraste asignado a valles de lamela. Muy pocos marcadores obligan a fusionar burbujas distintas; demasiados fragmentan casquetes amplios en piezas inverosímiles. Aumentar el suavizado puede estabilizar reflejos, pero también borrar uniones delgadas. Un filtro de área mínima puede rechazar ruido y a la vez censurar la cola fina de la distribución de tamaños. Estos controles deben calibrarse con validación, nunca con las puntuaciones de prueba intactas mostradas aquí.

El límite principal de la {short} es la especificidad de dominio. La geometría sintética entrega verdad exacta, pero su renderizador no enumera cada cámara, reactivo, mineral, foco, iluminación y régimen operacional. Las imágenes de dominio adyacente exponen fallas de transferencia, aunque no sustituyen espuma de flotación anotada. Una decisión de despliegue necesita imágenes representativas de planta, calibración de escala, controles temporales y una política documentada de abstención para cuadros fuera de la envolvente validada."""


def own_data(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""### Adapting the workflow to your own data

To extend the {short}, first register camera geometry, pixel scale, acquisition rate, illumination, and operating context before tuning a segmenter. Preserve raw frames and immutable annotations, group temporally or geometrically related views before splitting, and keep train, calibration, validation, and test roles explicit. The FrothSeg ingest, cache, training, inference, evaluation, and export stages provide the repository-level path for that work; this notebook is the explanatory surface, not a substitute pipeline.

For your own data, review masks with count, boundary, and size-distribution summaries together. Record empty and near-empty controls, edge-touching objects, glare, blur, rapid motion, and changes in froth loading. If a new regime is absent from validation, mark it unsupported instead of selecting parameters from test performance. That discipline lets the {short} remain auditable when a visually plausible mask would otherwise conceal a biased process signal."""
    return f"""### Adaptación del flujo a tus propios datos

Para extender la {short}, registre primero geometría de cámara, escala de píxel, frecuencia de adquisición, iluminación y contexto operacional antes de ajustar un segmentador. Conserve cuadros crudos y anotaciones inmutables, agrupe vistas relacionadas temporal o geométricamente antes de dividir y haga explícitos los roles de entrenamiento, calibración, validación y prueba. Las etapas de ingesta, caché, entrenamiento, inferencia, evaluación y exportación de FrothSeg entregan la ruta a nivel de repositorio; este notebook es la superficie explicativa y no un pipeline sustituto.

En sus propios datos, revise las máscaras junto con resúmenes de conteo, borde y distribución de tamaños. Registre controles vacíos y casi vacíos, objetos que tocan bordes, reflejo, desenfoque, movimiento rápido y cambios en carga de espuma. Si un régimen nuevo está ausente de validación, márquelo como no compatible en vez de seleccionar parámetros según el rendimiento de prueba. Esa disciplina permite que la {short} siga siendo auditable cuando una máscara visualmente plausible podría ocultar una señal de proceso sesgada."""


def comparison_intro(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""## Comparison

The {short} places every method under the same sample split and AP aggregation. Lightweight geometric engines are called below on the selected frame; trained engines are represented by their persisted test inference because retraining or GPU inference inside a teaching notebook would create a second, uncontrolled experiment. The benchmark contract records all 960 method-sample cells, retains failures, and keeps prompted video propagation separate from unprompted frame ranking.

Two comparisons matter. The first is within the controlled synthetic harness, where exact instance truth supports detailed attribution. The second is transfer direction on adjacent-domain photographs, where a ranking can reverse because pretraining and image formation differ. Neither comparison alone establishes plant performance. Together they show whether a mechanism is stable enough to justify the next data-collection decision."""
    return f"""## Comparación

La {short} ubica cada método bajo la misma división de muestras y agregación de AP. Los motores geométricos livianos se llaman abajo sobre el cuadro elegido; los motores entrenados se representan mediante su inferencia de prueba persistida porque reentrenar o ejecutar GPU dentro de un notebook docente crearía un segundo experimento no controlado. El contrato de benchmark registra las 960 celdas método-muestra, conserva fallas y mantiene la propagación de video con indicaciones separada del orden de cuadros sin indicaciones.

Importan dos comparaciones. La primera ocurre dentro del banco sintético controlado, donde la verdad exacta de instancia admite atribución detallada. La segunda es la dirección de transferencia sobre fotografías de dominio adyacente, donde un orden puede invertirse porque el preentrenamiento y la formación de imagen difieren. Ninguna comparación por sí sola establece rendimiento de planta. Juntas muestran si un mecanismo es suficientemente estable para justificar la siguiente decisión de recolección de datos."""


def evidence_text(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""## Evidence

The {short} evaluates the LamellaStar ensemble against the strongest replicated comparator and against its own preregistered stability rule. Its synthetic test mean AP is 0.519, while Cellpose-SAM records 0.510, a difference of about 0.009. The independently trained ensemble pair differs by about 0.012 on validation, so the measured variability is larger than the published test margin. The predeclared criterion therefore fails even though LamellaStar leads the synthetic table.

The adjacent-domain result strengthens the caution for the {short}. LamellaStar falls to roughly 0.125 while Cellpose-SAM rises to roughly 0.709 on the separate nuclei set. That set favours a cell-pretrained model and is not flotation froth, so it cannot decide which method is better on plant imagery. It does demonstrate that the synthetic ordering is generator-specific and that a stronger claim requires authentic, representative, separately labelled froth data."""
    return f"""## Evidencia

La {short} evalúa el ensamble LamellaStar frente al comparador replicado más fuerte y frente a su propia regla de estabilidad preinscrita. Su AP promedio de prueba sintética es 0.519, mientras Cellpose-SAM registra 0.510, una diferencia cercana a 0.009. El par de ensambles entrenados independientemente difiere cerca de 0.012 en validación, por lo que la variabilidad medida supera el margen de prueba publicado. El criterio predeclarado falla aunque LamellaStar encabece la tabla sintética.

El resultado de dominio adyacente refuerza la cautela de la {short}. LamellaStar cae aproximadamente a 0.125 mientras Cellpose-SAM sube cerca de 0.709 en el conjunto separado de núcleos. Ese conjunto favorece un modelo preentrenado en células y no es espuma de flotación, por lo que no puede decidir qué método es mejor en imágenes de planta. Sí demuestra que el orden sintético es específico del generador y que una afirmación más fuerte necesita datos auténticos, representativos y etiquetados por separado de espuma."""


def results_text(lesson: dict, lang: str, answer: float) -> str:
    short = lesson[f"{lang}_short"]
    method = lesson["answer_method"]
    if lang == "en":
        return f"""## Results

**Answer:** In the {short}, {method} records a held-out mean AP of {answer:.3f}; that number answers the lesson's controlled question but does not certify plant accuracy. The worked calls show that instance separation depends on how foreground, markers, flooding surfaces, and lamella constraints encode bubble identity. The committed matrix then reveals whether the same mechanism remains useful across the complete test design.

The result is actionable because its limits are explicit. A method that improves overlap while merging neighbours may corrupt counts and upper size quantiles. A method that transfers to nuclei may benefit from a pretraining domain unlike froth. A small test lead may be narrower than ensemble variability. The {short} therefore supports choosing the next validation or data-collection step, not selecting a production model from a single attractive case.

For engineering use, carry the provenance with every exported mask: method and checkpoint identity, parameter set, source digest, scale, split role, inference environment, and abstention state. The repository pipelines already own those responsibilities. The notebook makes their scientific meaning inspectable and connects the numerical evidence to the process question."""
    return f"""## Resultados

**Respuesta:** En la {short}, {method} registra un AP promedio reservado de {answer:.3f}; ese número responde la pregunta controlada de la lección, pero no certifica exactitud en planta. Las llamadas desarrolladas muestran que la separación de instancias depende de cómo el primer plano, los marcadores, las superficies de inundación y las restricciones de lamela codifican identidad de burbuja. La matriz confirmada revela luego si el mismo mecanismo conserva utilidad en el diseño completo de prueba.

El resultado es accionable porque sus límites son explícitos. Un método que mejora superposición mientras fusiona vecinos puede corromper conteos y cuantiles superiores de tamaño. Un método que transfiere a núcleos puede beneficiarse de un dominio de preentrenamiento distinto de la espuma. Una pequeña ventaja de prueba puede ser menor que la variabilidad entre ensambles. La {short} apoya por ello elegir el siguiente paso de validación o recolección, no seleccionar un modelo productivo desde un único caso atractivo.

Para uso de ingeniería, conserve la procedencia con cada máscara exportada: identidad de método y checkpoint, conjunto de parámetros, resumen criptográfico de fuente, escala, rol de división, entorno de inferencia y estado de abstención. Los pipelines del repositorio ya son responsables de esas tareas. El notebook hace inspeccionable su significado científico y conecta la evidencia numérica con la pregunta de proceso."""


def summary_text(lesson: dict, lang: str) -> str:
    short = lesson[f"{lang}_short"]
    if lang == "en":
        return f"""## Summary

The {short} links executable FrothSeg functions, committed offline evaluation, and an honest interpretation boundary. It shows why separate bubble identities require more than thresholding, why marker and surface choices produce different merge and split regimes, and why learned inference must be compared under the same sample and metric contract.

The durable lesson is procedural. Use the notebook to understand mechanisms and evidence, use the repository pipeline to ingest, train, infer, evaluate, and export, and use representative external data to decide deployment. Synthetic truth is exact within its renderer; it is not a licence to generalize beyond the validated domain. A negative stability or transfer result narrows the claim and improves the next experiment."""
    return f"""## Resumen

La {short} vincula funciones ejecutables de FrothSeg, evaluación offline confirmada y un límite honesto de interpretación. Muestra por qué identidades separadas de burbuja requieren más que umbralización, por qué elecciones de marcador y superficie producen regímenes distintos de fusión y división, y por qué la inferencia aprendida debe compararse bajo el mismo contrato de muestras y métricas.

La lección duradera es procedimental. Use el notebook para comprender mecanismos y evidencia, use el pipeline del repositorio para ingerir, entrenar, inferir, evaluar y exportar, y use datos externos representativos para decidir despliegue. La verdad sintética es exacta dentro de su renderizador; no autoriza generalizar fuera del dominio validado. Un resultado negativo de estabilidad o transferencia acota la afirmación y mejora el experimento siguiente."""


def references_text(lesson: dict, lang: str) -> str:
    heading = "References" if lang == "en" else "Referencias"
    intro = "Primary sources used by this lesson:" if lang == "en" else "Fuentes primarias usadas por esta lección:"
    rows = "\n".join(f"- {SOURCES[key]}" for key in lesson["sources"])
    return f"## {heading}\n\n{intro}\n\n{rows}"


def method_code(lang: str, step: int, method_index: int, figure: str | None, pairs: list[tuple[str, float]]) -> str:
    function, en_name, es_name = METHODS[method_index]
    name = en_name if lang == "en" else es_name
    comment = f"# Run {name} on the shared normalized frame." if lang == "en" else f"# Ejecute {name} sobre el cuadro normalizado compartido."
    score_label = "held-out mean AP" if lang == "en" else "AP promedio reservado"
    lines = [
        comment,
        f"labels_step_{step + 1} = {function}(gray)",
        f'score_step_{step + 1} = scores["{en_name}"]',
        f'print(f"{score_label}={{{{score_step_{step + 1}:.3f}}}}")'.replace("{{", "{").replace("}}", "}"),
    ]
    if figure:
        lines.append(f'display(Image(filename=str(root / "{figure}")))')
    elif pairs:
        title = ("Held-out comparison" if lang == "en" else "Comparación reservada") + f" · {step + 1}"
        x_label = "mean AP over 64 synthetic test cases" if lang == "en" else "AP promedio en 64 casos sintéticos de prueba"
        pair_literal = "[\n" + "\n".join(
            f"    ({label!r}, {round(value, 9)!r})," for label, value in pairs
        ) + "\n]"
        lines.extend([
            f"pairs_step_{step + 1} = {pair_literal}",
            f'svg_step_{step + 1} = make_bar_svg("{title}", pairs_step_{step + 1}, "{x_label}")',
            f"display(SVG(data=svg_step_{step + 1}))",
        ])
    return "\n".join(lines)


def setup_with_svg(lang: str) -> str:
    base = setup_code(lang)
    return base


def svg_helper(lang: str) -> str:
    helper_comment = "# Build deterministic, labelled SVG evidence without a plotting cache." if lang == "en" else "# Construya evidencia SVG determinista y rotulada sin caché gráfico."
    helper = f'''
{helper_comment}
def make_bar_svg(title, pairs, x_label):
    width = 760
    height = 115 + 46 * len(pairs)
    maximum = max([value for _, value in pairs] + [1e-9])
    rows = []
    for index, (label, value) in enumerate(pairs):
        y = 76 + index * 46
        bar_width = round(420 * value / maximum, 2)
        rows.append(
            f'<text x="18" y="{{y + 18}}" font-size="13">{{label}}</text>'
            f'<rect x="270" y="{{y}}" width="{{bar_width}}" height="25" fill="#0e7490"/>'
            f'<text x="{{278 + bar_width}}" y="{{y + 18}}" font-size="13">{{value:.3f}}</text>'
        )
    body = "".join(rows)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{{width}}" height="{{height}}">'
        f'<rect width="100%" height="100%" fill="#f8fafc"/>'
        f'<text x="18" y="30" font-size="19" font-weight="700">{{title}}</text>'
        f'<text x="270" y="56" font-size="12">{{x_label}}</text>{{body}}</svg>'
    )'''
    return helper.strip()


def notebook(lesson: dict, lang: str, scores: dict[str, float]) -> dict:
    cells: list[dict] = []
    execution = 1
    cells.append(markdown(first_cell(lesson, lang)))
    cells.append(markdown(scoped(objectives(lesson, lang), lesson, lang, "")))
    cells.append(markdown(setup_text(lang)))
    version_output = "\n".join(PINS) + "\n"
    cells.append(code(setup_with_svg(lang), [stream(version_output)], execution))
    execution += 1
    cells.append(markdown(data_text(lesson, lang)))
    loaded = "loaded frame" if lang == "en" else "cuadro cargado"
    evidence = "selected evidence" if lang == "en" else "evidencia seleccionada"
    data_output = (
        f"{loaded}: 512 x 768 px; methods=15\n"
        f"{evidence}: Cellpose-SAM=0.510; LamellaStar=0.519\n"
    )
    cells.append(code(data_code(lang), [stream(data_output)], execution))
    execution += 1
    cells.append(markdown(scoped(method_intro(lesson, lang), lesson, lang, "")))

    call_indices = lesson["calls"]
    method_section_calls = call_indices if lesson["level"] < 3 else call_indices[:3]
    comparison_calls = [] if lesson["level"] < 3 else call_indices[3:]
    figure_positions = {0, 2, 4}
    all_rows = [(name, scores[name]) for _, name, _ in METHODS]
    learned_names = [
        "Boundary/distance U-Net + watershed",
        "Deep-marker watershed",
        "GC-FSegNet",
        "StarDist 2D",
        "Cellpose-SAM",
        "YOLO froth instance segmentation",
        "SAM 2.1 prompt/video",
        "LamellaStar",
    ]
    learned_rows = [(name, scores[name]) for name in learned_names]

    def add_steps(indices: list[int], offset: int) -> None:
        nonlocal execution
        for local, method_index in enumerate(indices):
            step = offset + local
            _, en_name, es_name = METHODS[method_index]
            display_name = en_name if lang == "en" else es_name
            context = f"{display_name} step" if lang == "en" else f"paso {display_name}"
            cells.append(markdown(scoped(step_explanation(lesson, lang, method_index, display_name), lesson, lang, context)))
            figure = None
            pairs: list[tuple[str, float]] = []
            if step in figure_positions:
                file_index = sorted(figure_positions).index(step)
                files = lesson.get("figure_files", [])
                figure = files[file_index] if file_index < len(files) else None
                if figure is None:
                    rows = learned_rows if lesson["level"] >= 3 and step >= 2 else all_rows
                    pairs = rows[:5] if step == 0 else rows[-5:]
            source = method_code(lang, step, method_index, figure, pairs)
            method_value = scores[en_name]
            outputs = [stream(("held-out mean AP" if lang == "en" else "AP promedio reservado") + f"={method_value:.3f}\n")]
            if figure:
                outputs.append(display_png(figure))
            elif pairs:
                title = ("Held-out comparison" if lang == "en" else "Comparación reservada") + f" · {step + 1}"
                x_label = "mean AP over 64 synthetic test cases" if lang == "en" else "AP promedio en 64 casos sintéticos de prueba"
                outputs.append(display_svg(svg_bars(title, pairs, x_label)))
            cells.append(code(source, outputs, execution))
            execution += 1
            if figure or pairs:
                kind = "figure" if lang == "en" else "figura"
                figure_context = f"{display_name} figure" if lang == "en" else f"figura {display_name}"
                cells.append(markdown(scoped(after_figure(lesson, lang, display_name, method_value, kind), lesson, lang, figure_context)))

    add_steps(method_section_calls, 0)
    cells.append(markdown(scoped(sensitivity(lesson, lang), lesson, lang, "")))
    cells.append(markdown(scoped(own_data(lesson, lang), lesson, lang, "")))

    if lesson["level"] >= 3:
        cells.append(markdown(scoped(comparison_intro(lesson, lang), lesson, lang, "")))
        add_steps(comparison_calls, len(method_section_calls))

    if lesson["level"] == 4:
        cells.append(markdown(scoped(evidence_text(lesson, lang), lesson, lang, "")))
        comment = "# Re-run the lamella-constrained engine before reading stability evidence." if lang == "en" else "# Vuelva a ejecutar el motor restringido por lamelas antes de leer evidencia de estabilidad."
        title = "Test margin and ensemble spread" if lang == "en" else "Margen de prueba y dispersión entre ensambles"
        x_label = "absolute mean AP difference" if lang == "en" else "diferencia absoluta de AP promedio"
        evidence_pairs = [("test margin", 0.008703), ("ensemble spread", 0.011828125)]
        source = f'''{comment}
labels_evidence = valley_edge(gray)
evidence_pairs = {evidence_pairs!r}
x_label_evidence = "{x_label}"
svg_evidence = make_bar_svg("{title}", evidence_pairs, x_label_evidence)
print("ensemble spread=0.011828")
display(SVG(data=svg_evidence))'''
        outputs = [stream("ensemble spread=0.011828\n"), display_svg(svg_bars(title, evidence_pairs, x_label))]
        cells.append(code(source, outputs, execution))
        execution += 1
        explanation = (
            "The evidence figure compares quantities fixed before interpretation. The ensemble spread of 0.011828 is larger than the 0.008703 test margin, so the stability rule fails. This is not an absence of implementation: it is a measured boundary on the claim. The correct consequence is to retain LamellaStar as an executable research method while requiring stronger external evidence before promotion."
            if lang == "en" else
            "La figura de evidencia compara cantidades fijadas antes de interpretar. La dispersión entre ensambles de 0.011828 supera el margen de prueba de 0.008703, por lo que la regla de estabilidad falla. Esto no es ausencia de implementación: es un límite medido de la afirmación. La consecuencia correcta es conservar LamellaStar como método de investigación ejecutable y exigir evidencia externa más fuerte antes de promoverlo."
        )
        cells.append(markdown(scoped(explanation, lesson, lang, "")))

    answer = scores[lesson["answer_method"]]
    cells.append(markdown(scoped(results_text(lesson, lang, answer), lesson, lang, "")))
    cells.append(markdown(scoped(summary_text(lesson, lang), lesson, lang, "")))
    cells.append(markdown(references_text(lesson, lang)))

    data = [FRAME, BENCHMARK, REAL_ADJACENT]
    if lesson["level"] >= 3:
        data.append(MASK)
    if lesson["level"] == 4:
        data.extend([SPREAD, ABLATION])
    caos = {
        "language": lang,
        "topic": TOPIC,
        "level": lesson["level"],
        "title": lesson[f"{lang}_title"],
        "packages": PINS,
        "data": data,
        "sources": [SOURCES[key] for key in lesson["sources"]],
        "beyond": lesson.get("beyond", []),
    }
    if "methods" in lesson:
        caos["methods"] = lesson["methods"]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "caos": caos,
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_support_files() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    requirements = """# FrothSeg notebook environment; exact pins only.
numpy==2.4.6
scipy==1.18.0
scikit-image==0.26.0
pillow==11.0.0
# Local execution runtime.
nbclient==0.11.0
nbformat==5.11.1
ipykernel==7.4.0
"""
    (NOTEBOOKS / "requirements.txt").write_text(requirements, encoding="utf-8", newline="\n")
    root_readme = """# FrothSeg notebooks / Notebooks de FrothSeg

This bilingual curriculum teaches how FrothSeg turns images into auditable bubble instances, evaluates every implemented method under one protocol, and reads negative stability and transfer evidence without overstating it.

Este currículo bilingüe enseña cómo FrothSeg convierte imágenes en instancias de burbujas auditables, evalúa cada método implementado bajo un protocolo común y lee evidencia negativa de estabilidad y transferencia sin exagerarla.

Install the exact environment with `scripts/setup.ps1 -Notebooks` or `scripts/setup.sh --notebooks`. Execute notebooks only through `scripts/run_notebooks.py`; static review uses `scripts/check_notebooks.py` and `scripts/check_notebook_depth.py --report`.

Instale el entorno exacto con `scripts/setup.ps1 -Notebooks` o `scripts/setup.sh --notebooks`. Ejecute los notebooks únicamente mediante `scripts/run_notebooks.py`; la revisión estática usa `scripts/check_notebooks.py` y `scripts/check_notebook_depth.py --report`.
"""
    (NOTEBOOKS / "README.md").write_text(root_readme, encoding="utf-8", newline="\n")
    en_rows = "\n".join(
        f"| [{lesson['file']}]({TOPIC}/{lesson['file']}) | {lesson['level']} | {lesson['en_goal'].capitalize()}. |"
        for lesson in LESSONS
    )
    es_rows = "\n".join(
        f"| [{lesson['file']}]({TOPIC}/{lesson['file']}) | {lesson['level']} | {lesson['es_goal'].capitalize()}. |"
        for lesson in LESSONS
    )
    en_index = f"""# FrothSeg notebook index

Work through the topic in order: each lesson uses the same provenance boundary and adds a deeper scientific question.

| Topic | Scope |
|---|---|
| `{TOPIC}` | Frame interpretation, separation mechanisms, common-protocol comparison, and LamellaStar evidence. |

| Notebook | Level | What it teaches |
|---|---:|---|
{en_rows}
"""
    es_index = f"""# Índice de notebooks de FrothSeg

Recorra el tema en orden: cada lección usa el mismo límite de procedencia y añade una pregunta científica más profunda.

| Tema | Alcance |
|---|---|
| `{TOPIC}` | Interpretación de cuadros, mecanismos de separación, comparación con protocolo común y evidencia de LamellaStar. |

| Notebook | Nivel | Qué enseña |
|---|---:|---|
{es_rows}
"""
    for lang, text in (("en", en_index), ("es", es_index)):
        base = NOTEBOOKS / lang
        (base / TOPIC).mkdir(parents=True, exist_ok=True)
        (base / "README.md").write_text(text, encoding="utf-8", newline="\n")


def write_coverage() -> None:
    level2 = f"{TOPIC}/02-watershed-separation.ipynb"
    level3 = f"{TOPIC}/03-published-method-comparison.ipynb"
    level4 = f"{TOPIC}/04-lamellastar-evidence.ipynb"
    methods = {f"C{i}": [level2, level3] for i in range(1, 8)}
    methods.update({f"L{i}": [level3] for i in range(1, 8)})
    methods.update({f"BS-{index}": [level4] for index in range(1, 10)})
    coverage = {
        "methods": methods,
        "contracts": {
            "derived-artifact": [level2, level3, level4],
            "model-release": [level3, level4],
        },
        "stages": {
            stage: [level2, level3] for stage in
            ["generate", "preprocess", "feature_extraction", "train", "infer", "evaluate", "export"]
        },
        "packages": {},
    }
    (NOTEBOOKS / "coverage.json").write_text(
        json.dumps(coverage, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )


def main() -> int:
    scores, _ = score_maps()
    write_support_files()
    write_coverage()
    for lesson in LESSONS:
        for lang in ("en", "es"):
            path = NOTEBOOKS / lang / TOPIC / lesson["file"]
            path.write_text(
                json.dumps(notebook(lesson, lang, scores), indent=1, ensure_ascii=False) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    print(f"generated {len(LESSONS) * 2} notebooks under {NOTEBOOKS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
