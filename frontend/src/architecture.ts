import type { ArchitectureConfig } from '@fasl-work/caos-app-shell';
import productSvg from './assets/architecture/01-the-app.svg?raw';
import lanesSvg from './assets/architecture/02-lanes.svg?raw';
import flowSvg from './assets/architecture/03-web-flow.svg?raw';
import methodsSvg from './assets/architecture/04-the-science.svg?raw';
import contractsSvg from './assets/architecture/05-data-contracts.svg?raw';

export const architecture: ArchitectureConfig = {
  tabs: [
    {
      id: 'product',
      en: 'The product',
      es: 'El producto',
      svg: productSvg,
      body_en:
        'FrothSeg is a complete instance-segmentation system. Its reproducible workflow covers data generation, leakage-resistant splits, threshold, watershed and superpixel algorithms, GPU training, official foundation-model inference, calibration, evaluation, export, and temporal analysis.\n\nThe website presents all 16 offline methods across 12 selected cases and five eight-frame sequences: 192 still-result pairs, 80 method/sequence pairs, and 640 prediction frames. The empty-image diagnostic remains in the 13-case benchmark, while local uploads expose only Otsu with connected components, marker-controlled watershed, distance-transform watershed, and SlimSAM.',
      body_es:
        'FrothSeg es un sistema completo de segmentación de instancias. Su flujo reproducible cubre generación de datos, splits sin fuga, algoritmos de umbral, watershed y superpíxeles, entrenamiento GPU, inferencia con modelos fundacionales, calibración, evaluación, exportación y análisis temporal.\n\nLa web presenta los 16 métodos offline en 12 casos seleccionados y cinco secuencias de ocho cuadros: 192 pares de resultados estáticos, 80 pares método/secuencia y 640 cuadros de predicción. El diagnóstico con imagen vacía permanece en el benchmark de 13 casos, mientras que las cargas locales exponen sólo Otsu con componentes conexas, watershed controlado por marcadores, watershed por transformada de distancia y SlimSAM.',
    },
    {
      id: 'methods',
      en: 'Implemented approaches',
      es: 'Métodos implementados',
      svg: methodsSvg,
      body_en:
        'The registry contains 16 implemented offline methods: seven reproducible image-processing pipelines, five task-trained networks, the official Cellpose-SAM and SAM 2.1 integrations, and two evaluated research methods. N1 LamellaStar is the learned research model; N9 ConstraintDistill is a constrained selector over frozen, already implemented arms.\n\nConstraintDistill records AP 0.5963 on the controlled synthetic test and is available only as offline precomputed research evidence. That result establishes performance on this exact synthetic contract, not plant accuracy or a general conclusion relative to published methods.',
      body_es:
        'El registro contiene 16 métodos offline implementados: siete flujos reproducibles de procesamiento de imágenes, cinco redes entrenadas para la tarea, las integraciones oficiales de Cellpose-SAM y SAM 2.1, y dos métodos de investigación evaluados. N1 LamellaStar es el modelo de investigación aprendido; N9 ConstraintDistill es un selector restringido sobre brazos congelados ya implementados.\n\nConstraintDistill registra AP 0,5963 en la prueba sintética controlada y está disponible sólo como evidencia de investigación offline precalculada. El resultado establece desempeño para este contrato sintético exacto, no exactitud de planta ni una conclusión general frente a métodos publicados.',
    },
    {
      id: 'flow',
      en: 'Data flow',
      es: 'Flujo de datos',
      svg: flowSvg,
      body_en:
        'Exact synthetic geometry and independent appearance variants are grouped before splitting. Training, validation, calibration, and untouched test never share a latent geometry group. Models are trained or loaded from official checkpoints, calibrated without test access, evaluated once, and exported with provenance.\n\nA dedicated showcase stage converts all 16 methods by 12 presentation cases into 192 checked label/preview pairs. The temporal stage adds five sequences by 16 methods, preserving 80 checked sequence pairs and 640 prediction frames. The 13th empty-image diagnostic is retained in the 1,024-cell held-out benchmark.',
      body_es:
        'La geometría sintética exacta y las variantes de apariencia independientes se agrupan antes del split. Entrenamiento, validación, calibración y test no utilizado durante el ajuste nunca comparten un grupo geométrico latente. Los modelos se entrenan o cargan desde checkpoints oficiales, se calibran sin acceso al test, se evalúan una vez y se exportan con procedencia.\n\nUna etapa específica genera 192 pares verificados de etiquetas y vistas previas, correspondientes a 16 métodos por 12 casos de presentación. La etapa temporal agrega cinco secuencias por 16 métodos, con 80 pares de secuencia verificados y 640 cuadros de predicción. El diagnóstico con imagen vacía se conserva en el benchmark retenido de 1.024 celdas.',
    },
    {
      id: 'lanes',
      en: 'Compute placement',
      es: 'Ubicación del cómputo',
      svg: lanesSvg,
      body_en:
        'Offline compute is mandatory for data generation, training, official research runtimes, full evaluation, temporal sweeps, and export. Replay serves checked results for every method and canonical case. Upload interaction is limited to cross-checked browser implementations of Otsu with connected components, highlight-seeded watershed, distance-transform watershed and SlimSAM.\n\nGradient immersion watershed, H-minima watershed, SLIC with region-adjacency merging, lamella-valley constrained watershed, and every learned or foundation-model result remain offline. The browser never retrains or recomputes the benchmark.',
      body_es:
        'El cómputo offline es obligatorio para generación de datos, entrenamiento, runtimes oficiales, evaluación completa, barridos temporales y exportación. La reproducción sirve resultados verificados para cada método y caso canónico. La interacción con cargas se limita a Otsu con componentes conexas, watershed sembrado por reflejos, watershed por transformada de distancia y SlimSAM, todos verificados contra el flujo offline correspondiente.\n\nWatershed por inmersión de gradiente, watershed H-minima, SLIC con fusión por grafo de adyacencia, watershed restringido por valles de lamela y todos los resultados aprendidos o fundacionales permanecen offline. El navegador nunca reentrena ni recalcula el benchmark.',
    },
    {
      id: 'contracts',
      en: 'Contracts',
      es: 'Contratos',
      svg: contractsSvg,
      body_en:
        'The ingestion schema validates real images. Artifact records preserve format, byte size, and SHA-256. Model manifests add dataset checksum, split, seed, environment, device, checkpoint lineage, calibration, metrics, and parity. The release report records all 16 methods, the 1,024 held-out method/sample cells, the 192-pair still manifest, and temporal coverage of 80 method/sequence pairs and 640 prediction frames.\n\nSynthetic AP is controlled-benchmark evidence, never plant accuracy.',
      body_es:
        'El esquema de ingesta valida imágenes reales. Los registros de artefactos conservan formato, tamaño y SHA-256. Los manifiestos de modelos agregan checksum del dataset, split, semilla, entorno, dispositivo, linaje del checkpoint, calibración, métricas y paridad. El informe de versión registra los 16 métodos, las 1.024 celdas método/muestra retenidas, el manifiesto estático de 192 pares y la cobertura temporal de 80 pares método/secuencia y 640 cuadros de predicción.\n\nEl AP sintético es evidencia controlada, nunca exactitud de planta.',
    },
  ],
};
