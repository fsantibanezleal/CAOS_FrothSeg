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
        'FrothSeg is a complete instance-segmentation system. Its reproducible workflow covers data generation, leakage-resistant splits, threshold, watershed and superpixel algorithms, GPU training, official foundation-model inference, calibration, evaluation, export, and temporal analysis.\n\nThe website presents all 15 methods across 12 selected cases. The empty-image diagnostic remains in the 13-case benchmark, and four verified methods are available for local uploads.',
      body_es:
        'FrothSeg es un sistema completo de segmentación de instancias. Su flujo reproducible cubre generación de datos, splits sin fuga, algoritmos de umbral, watershed y superpíxeles, entrenamiento GPU, inferencia con modelos fundacionales, calibración, evaluación, exportación y análisis temporal.\n\nLa web presenta los 15 métodos en 12 casos seleccionados. El diagnóstico con imagen vacía permanece en el benchmark de 13 casos, y cuatro métodos verificados están disponibles para cargas locales.',
    },
    {
      id: 'methods',
      en: 'Implemented approaches',
      es: 'Métodos implementados',
      svg: methodsSvg,
      body_en:
        'The registry contains 15 implemented offline methods: seven reproducible image-processing pipelines, five task-trained networks, the official Cellpose-SAM and SAM 2.1 integrations, and the evaluated LamellaStar research model.\n\nLamellaStar records AP 0.5186 and Cellpose-SAM AP 0.5099 on the controlled synthetic test. The 0.0087 margin is smaller than the measured 0.0118 ensemble spread, so the comparison does not establish a reliable difference.',
      body_es:
        'El registro contiene 15 métodos offline implementados: siete flujos reproducibles de procesamiento de imágenes, cinco redes entrenadas para la tarea, las integraciones oficiales de Cellpose-SAM y SAM 2.1, y el modelo de investigación LamellaStar evaluado.\n\nLamellaStar registra AP 0,5186 y Cellpose-SAM AP 0,5099 en la prueba sintética controlada. El margen de 0,0087 es menor que la dispersión entre ensambles de 0,0118, por lo que la comparación no establece una diferencia confiable.',
    },
    {
      id: 'flow',
      en: 'Data flow',
      es: 'Flujo de datos',
      svg: flowSvg,
      body_en:
        'Exact synthetic geometry and independent appearance variants are grouped before splitting. Training, validation, calibration, and untouched test never share a latent geometry group. Models are trained or loaded from official checkpoints, calibrated without test access, evaluated once, and exported with provenance.\n\nA dedicated showcase stage converts all 15 methods by 12 presentation cases into 180 checked label and preview pairs for the workbench. The 13th empty-image diagnostic is retained in benchmark evidence.',
      body_es:
        'La geometría sintética exacta y las variantes de apariencia independientes se agrupan antes del split. Entrenamiento, validación, calibración y test no utilizado durante el ajuste nunca comparten un grupo geométrico latente. Los modelos se entrenan o cargan desde checkpoints oficiales, se calibran sin acceso al test, se evalúan una vez y se exportan con procedencia.\n\nUna etapa específica genera 180 pares verificados de etiquetas y vistas previas, correspondientes a 15 métodos por 12 casos de presentación. El diagnóstico con imagen vacía se conserva como evidencia del benchmark.',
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
        'The ingestion schema validates real images. Artifact records preserve format, byte size, and SHA-256. Model manifests add dataset checksum, split, seed, environment, device, checkpoint lineage, calibration, metrics, and parity. The release report also records all 15 methods, temporal evidence, the 180-pair presentation manifest, and the separate 13-case benchmark contract.\n\nSynthetic AP is controlled-benchmark evidence, never plant accuracy.',
      body_es:
        'El esquema de ingesta valida imágenes reales. Los registros de artefactos conservan formato, tamaño y SHA-256. Los manifiestos de modelos agregan checksum del dataset, split, semilla, entorno, dispositivo, linaje del checkpoint, calibración, métricas y paridad. El informe de versión también registra los 15 métodos, la evidencia temporal, el manifiesto de presentación con 180 pares y el contrato separado del benchmark de 13 casos.\n\nEl AP sintético es evidencia controlada, nunca exactitud de planta.',
    },
  ],
};
