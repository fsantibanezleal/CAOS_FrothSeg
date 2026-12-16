# Requirements: FrothSeg companion website

| ID | Requirement | Gate |
|---|---|---|
| WS-001 | THE site SHALL render the bilingual executive brief before the technical introduction and SHALL keep the complete technical material available. | `scripts/check_sdd.py` |
| WS-002 | THE site SHALL provide three to six ordered guided-story routes that use the same cases, methods, provenance, and metrics as the workbench. | `frontend/scripts/check_story_mode.mjs` |
| WS-003 | WHEN any registered route is opened directly with the configured Pages base, THE production build SHALL return the application rather than a broken dynamic import. | `frontend/scripts/gate.mjs` |
| WS-004 | THE public site SHALL use the configured canonical HTTPS origin and SHALL refuse a Pages fallback or mismatched CNAME. | `scripts/check_live.py` |
| WS-005 | THE site SHALL preserve a useful rendered instrument, navigation, language, and theme at phone, tablet, and desktop viewports. | `frontend/scripts/gate.mjs` |
