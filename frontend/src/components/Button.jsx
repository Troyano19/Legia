const BASE =
  'inline-flex min-h-11 min-w-11 cursor-pointer items-center justify-center gap-2 rounded-ui border border-solid border-line bg-surface px-3 text-base font-semibold text-fg no-underline transition-colors enabled:hover:border-accent enabled:hover:bg-accent-tint enabled:hover:text-accent disabled:cursor-not-allowed disabled:border-line-soft disabled:bg-transparent disabled:text-muted';

export default function Button({ as: Component = 'button', className = '', ...props }) {
  const typeProps = Component === 'button' ? { type: 'button' } : {};
  return <Component {...typeProps} className={`${BASE} ${className}`} {...props} />;
}
