import { defineConfig, presetWind4 } from 'unocss';

/*
  Sistema de diseño de Legia.
  Colores, tipografía, radio y márgenes salen de aquí: en el JSX solo se usan estas clases.
  Concepto: un pendón leonés extendido abre la página y el traductor es la pieza central.
*/
const LIGHT = `
  --bg: #ffffff;
  --surface: #ffffff;
  --read: #faf5f0;
  --fg: #2a1216;
  --muted: #66494f;
  --line: #8f7a7e;
  --line-soft: #e3d8da;
  --accent: #7a1128;
  --accent-tint: #f8ecee;
  --on-accent: #ffffff;
  --gold-text: #7a5900;
`;

const DARK = `
  --bg: #1b0c10;
  --surface: #26131a;
  --read: #311a20;
  --fg: #fbf4ef;
  --muted: #d9c3c6;
  --line: #a58a8f;
  --line-soft: #4b2e35;
  --accent: #f0cd6c;
  --accent-tint: #3a2028;
  --on-accent: #2a1216;
  --gold-text: #f0cd6c;
  color-scheme: dark;
`;

const BASE = `
  :root {
    ${LIGHT}
    --gutter-left: max(16px, env(safe-area-inset-left, 0px));
    --gutter-right: max(16px, env(safe-area-inset-right, 0px));
    --farpa: clamp(1.75rem, 6vw, 4.5rem);
  }
  @media (min-width: 48rem) {
    :root {
      --gutter-left: max(32px, env(safe-area-inset-left, 0px));
      --gutter-right: max(32px, env(safe-area-inset-right, 0px));
    }
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme='light']) { ${DARK} }
  }
  :root[data-theme='dark'] { ${DARK} }

  body {
    margin: 0;
    background: var(--bg);
    color: var(--fg);
    font-family: 'Source Sans 3 Variable', 'Source Sans 3', 'Noto Sans', 'Segoe UI', sans-serif;
    font-size: 1.125rem;
    line-height: 1.5;
  }
  :focus-visible {
    outline: 3px solid var(--accent);
    outline-offset: 2px;
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      animation-duration: 0.01ms !important;
      transition-duration: 0.01ms !important;
    }
  }
`;

export default defineConfig({
  presets: [presetWind4()],
  preflights: [{ getCSS: () => BASE }],
  shortcuts: {
    gutter: 'pl-[var(--gutter-left)] pr-[var(--gutter-right)]',
  },
  theme: {
    colors: {
      bg: 'var(--bg)',
      surface: 'var(--surface)',
      read: 'var(--read)',
      fg: 'var(--fg)',
      muted: 'var(--muted)',
      line: 'var(--line)',
      'line-soft': 'var(--line-soft)',
      accent: 'var(--accent)',
      'accent-tint': 'var(--accent-tint)',
      'on-accent': 'var(--on-accent)',
      'gold-text': 'var(--gold-text)',
      granate: '#7a1128',
      'on-band-muted': '#f6e9c8',
    },
    font: {
      // Source Sans 3 incluye ḷ y ḥ, necesarias para escribir leonés y asturiano.
      display: "'Forum', 'Iowan Old Style', 'Palatino Linotype', Georgia, serif",
    },
    radius: {
      ui: '4px',
    },
  },
});
