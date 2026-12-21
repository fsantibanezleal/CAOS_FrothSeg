import { StoryFrame, useShellLang, type StoryStep } from '@fasl-work/caos-app-shell';
import { useMemo, type ReactNode } from 'react';
import { useNavigate, useParams, useSearchParams } from 'react-router-dom';

type StoryId = 'context' | 'separation' | 'dynamics' | 'decision';

const text = (en: string, es: string) => ({ en, es });

function Stage({ children, accent = '#2aa99d' }: { children: ReactNode; accent?: string }) {
  return (
    <div style={{ minHeight: 420, display: 'grid', placeItems: 'center', padding: '2rem', background: 'linear-gradient(145deg, color-mix(in srgb, var(--color-bg) 92%, white), color-mix(in srgb, var(--color-surface) 84%, #dcebea))' }}>
      <div style={{ width: 'min(780px, 100%)', border: '1px solid var(--color-border)', borderRadius: 24, background: 'var(--color-surface)', boxShadow: '0 18px 48px rgba(17,50,62,.14)', overflow: 'hidden' }}>
        <div style={{ height: 8, background: accent }} />
        <div style={{ padding: '1.75rem' }}>{children}</div>
      </div>
    </div>
  );
}

function BubbleField() {
  const bubbles = [
    [82, 74, 52], [172, 64, 58], [255, 86, 53], [330, 67, 45],
    [65, 166, 50], [154, 157, 59], [247, 170, 56], [337, 155, 49],
  ];
  return (
    <svg viewBox="0 0 420 240" role="img" aria-label="Touching froth bubbles with weak boundaries" style={{ width: '100%', maxHeight: 280 }}>
      <defs><radialGradient id="storyBubble" cx="35%" cy="30%"><stop stopColor="#fff"/><stop offset=".38" stopColor="#a9dfd8"/><stop offset="1" stopColor="#21877c"/></radialGradient></defs>
      <rect width="420" height="240" rx="18" fill="#11343e"/>
      {bubbles.map(([cx, cy, r], index) => <circle key={index} cx={cx} cy={cy} r={r} fill="url(#storyBubble)" stroke="#d8f2ee" strokeWidth="4" opacity={index === 5 ? .72 : 1}/>) }
      <ellipse cx="220" cy="116" rx="100" ry="44" fill="#fff" opacity=".36"/>
    </svg>
  );
}

function SeparationStage({ es }: { es: boolean }) {
  return (
    <Stage accent="#4f8fcb">
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, alignItems: 'stretch' }}>
        {[
          [es ? 'Imagen' : 'Image', 'radial-gradient(circle at 35% 30%, #fff 0 8%, #86cfc5 15%, #247f78 68%, #123d46 70%)'],
          [es ? 'Instancias' : 'Instances', 'conic-gradient(from 30deg, #5aa9d6, #45b69c, #f2aa4c, #d56b89, #5aa9d6)'],
          [es ? 'Mediciones' : 'Measurements', 'linear-gradient(135deg, #153e50, #2d7084)'],
        ].map(([label, background], index) => (
          <div key={label} style={{ border: '1px solid var(--color-border)', borderRadius: 18, overflow: 'hidden' }}>
            <div style={{ height: 150, background }} />
            <div style={{ padding: 14, fontWeight: 700 }}>{index + 1}. {label}</div>
          </div>
        ))}
      </div>
      <p style={{ margin: '1.25rem 0 0' }}>{es ? 'La mascara no es el final: permite contar, medir tamano y revisar cada error.' : 'The mask is not the endpoint: it enables counting, size measurement and inspection of every error.'}</p>
    </Stage>
  );
}

function DynamicsStage({ es }: { es: boolean }) {
  return (
    <Stage accent="#8d71c9">
      <svg viewBox="0 0 720 280" role="img" aria-label="Bubble identities persisting through a sequence" style={{ width: '100%' }}>
        {[0, 1, 2, 3].map((frame) => (
          <g key={frame} transform={`translate(${frame * 176 + 4} 16)`}>
            <rect width="160" height="210" rx="16" fill="#163844"/>
            <circle cx={48 + frame * 7} cy={62 + frame * 3} r="29" fill="#2ab7a9"/><text x={48 + frame * 7} y={68 + frame * 3} textAnchor="middle" fill="#fff" fontWeight="700">A</text>
            <circle cx={110 + frame * 5} cy={124 - frame * 2} r="36" fill="#5d9fd3"/><text x={110 + frame * 5} y={130 - frame * 2} textAnchor="middle" fill="#fff" fontWeight="700">B</text>
            {frame < 3 && <><circle cx={47 + frame * 5} cy={165 - frame * 4} r="22" fill="#ef9e43"/><text x={47 + frame * 5} y={170 - frame * 4} textAnchor="middle" fill="#fff" fontWeight="700">C</text></>}
            <text x="80" y="198" textAnchor="middle" fill="#c4dce1" fontSize="12">t{frame}</text>
          </g>
        ))}
      </svg>
      <p style={{ margin: 0 }}>{es ? 'Las identidades persistentes separan transporte, coalescencia y estallido de simples cambios de mascara.' : 'Persistent identities separate transport, coalescence and bursting from ordinary mask changes.'}</p>
    </Stage>
  );
}

function DecisionStage({ es }: { es: boolean }) {
  const rows = es
    ? [['Evidencia', 'Casos precalculados y trazables'], ['Interaccion', 'Metodos livianos validados'], ['Limite', 'Evidencia sintetica no es exactitud de planta']]
    : [['Evidence', 'Precomputed, traceable cases'], ['Interaction', 'Validated lightweight methods'], ['Boundary', 'Synthetic evidence is not plant accuracy']];
  return (
    <Stage accent="#ef9e43">
      <div style={{ display: 'grid', gap: 12 }}>
        {rows.map(([label, value], index) => <div key={label} style={{ display: 'grid', gridTemplateColumns: '140px 1fr', gap: 16, padding: 18, borderRadius: 16, background: index === 2 ? 'color-mix(in srgb, #ef9e43 15%, var(--color-surface))' : 'color-mix(in srgb, var(--color-surface) 92%, var(--color-accent))' }}><strong>{label}</strong><span>{value}</span></div>)}
      </div>
      <a href="/" style={{ display: 'inline-flex', marginTop: 22, padding: '.75rem 1rem', borderRadius: 12, background: '#17685f', color: '#fff', fontWeight: 700, textDecoration: 'none' }}>{es ? 'Abrir el banco de trabajo' : 'Open the workbench'}</a>
    </Stage>
  );
}

export default function Story() {
  const es = useShellLang() === 'es';
  const navigate = useNavigate();
  const { step } = useParams();
  const [params] = useSearchParams();
  const active = (['context', 'separation', 'dynamics', 'decision'].includes(step ?? '') ? step : 'context') as StoryId;
  const steps = useMemo<StoryStep[]>(() => [
    {
      id: 'context', number: 1, verb: text('Observe', 'Observar'), accent: 1,
      headline: text('The surface is the sensor', 'La superficie es el sensor'),
      summary: text('A fixed camera sees changing caps, lamellae and motion above the flotation cell.', 'Una camara fija ve cupulas, lamelas y movimiento sobre la celda de flotacion.'),
      href: '/story/context',
      stage: <Stage><BubbleField /></Stage>,
      panel: <p>{es ? 'La apariencia responde a aireacion, reactivos, carga, iluminacion y transporte. La imagen es una proyeccion, no una medicion fisica completa.' : 'Appearance responds to aeration, reagents, loading, illumination and transport. The image is a projection, not a complete physical measurement.'}</p>,
    },
    {
      id: 'separation', number: 2, verb: text('Separate', 'Separar'), accent: 2,
      headline: text('One region per bubble', 'Una region por burbuja'),
      summary: text('Instance masks turn a surface image into countable and measurable objects.', 'Las mascaras de instancia convierten la superficie en objetos contables y medibles.'),
      href: '/story/separation', stage: <SeparationStage es={es} />,
      panel: <p>{es ? 'Dieciseis metodos offline comparten un contrato: 1.024 celdas metodo/muestra en el test y 192 pares precalculados en los casos visibles. ConstraintDistill permanece como investigacion offline; las cargas usan Otsu con componentes conexas, dos variantes verificadas de watershed y SlimSAM.' : 'Sixteen offline methods share one contract: 1,024 method/sample cells on the test and 192 precomputed pairs across the visible cases. ConstraintDistill remains offline research; uploads use Otsu with connected components, two verified watershed variants, and SlimSAM.'}</p>,
    },
    {
      id: 'dynamics', number: 3, verb: text('Track', 'Rastrear'), accent: 3,
      headline: text('Identity adds the process dimension', 'La identidad agrega la dimension de proceso'),
      summary: text('Sequences reveal persistence and events that a single frame cannot show.', 'Las secuencias revelan persistencia y eventos que un solo cuadro no muestra.'),
      href: '/story/dynamics', stage: <DynamicsStage es={es} />,
      panel: <p>{es ? 'Las cinco secuencias cubren 80 pares metodo/secuencia y 640 cuadros de prediccion. IDF1, HOTA, cambios de identidad y eventos se reportan aparte de la segmentacion por cuadro.' : 'Five sequences cover 80 method/sequence pairs and 640 prediction frames. IDF1, HOTA, identity switches, and events are reported apart from frame segmentation.'}</p>,
    },
    {
      id: 'decision', number: 4, verb: text('Decide', 'Decidir'), accent: 4,
      headline: text('Evidence before deployment', 'Evidencia antes del despliegue'),
      summary: text('Offline evidence, clear limits and a narrow live lane keep the claim aligned with the data.', 'Evidencia offline, limites claros y un carril en vivo acotado mantienen la afirmacion alineada con los datos.'),
      href: '/story/decision', stage: <DecisionStage es={es} />,
      panel: <p>{es ? 'El banco sintetico permite comparacion exacta y reproducible. La validacion autentica de planta sigue siendo una puerta separada.' : 'The synthetic bench enables exact, reproducible comparison. Authentic plant validation remains a separate gate.'}</p>,
    },
  ], [es]);
  const query = params.toString();
  return <StoryFrame steps={steps} activeId={active} mobileStageMinHeight={480} onStepChange={(next) => navigate(`/story/${next}${query ? `?${query}` : ''}`)} onExit={() => navigate('/app?from=story')} />;
}
