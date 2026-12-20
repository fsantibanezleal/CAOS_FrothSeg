import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import { SequenceVideoPreview } from './SequenceWorkbench';
import type { SequenceVideoRecord } from '../lib/workbench';

const video: SequenceVideoRecord = {
  sequence_id: 'poly-normal',
  label: 'Poly Normal sequence',
  frame_count: 8,
  fps: 4,
  duration_seconds: 2,
  outputs: {
    webm: {
      path: 'showcase/temporal/videos/poly-normal.webm',
      media_type: 'video/webm',
      sha256: 'a'.repeat(64),
      bytes: 100,
    },
    mp4: {
      path: 'showcase/temporal/videos/poly-normal.mp4',
      media_type: 'video/mp4',
      sha256: 'b'.repeat(64),
      bytes: 100,
    },
  },
};

describe('SequenceVideoPreview', () => {
  it('renders native inline controls with WebM and MP4 fallback without removing analysis guidance', () => {
    const html = renderToStaticMarkup(
      <SequenceVideoPreview
        video={video}
        posterPath="showcase/temporal/poly-normal/000/source.png"
        label="Nominal polydisperse flow"
        es={false}
      />,
    );

    expect(html).toContain('<video controls="" playsInline="" preload="metadata"');
    expect(html).toContain('type="video/webm"');
    expect(html).toContain('type="video/mp4"');
    expect(html).toContain('frame-level masks, identities, events, and metrics');
    expect(html).toContain('/data/showcase/temporal/poly-normal/000/source.png');
  });
});
