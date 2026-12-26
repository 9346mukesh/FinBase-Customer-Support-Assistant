export default function BrandMark({
  size = 38,
  tone = 'marigold',
  className = '',
}) {
  return (
    <span
      className={`brand-mark brand-mark--${tone} ${className}`.trim()}
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <svg
        viewBox="0 0 24 24"
        width={Math.round(size * 0.62)}
        height={Math.round(size * 0.62)}
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        focusable="false"
      >
        <path d="M7.5 5.5v13" />
        <path d="M7.5 5.5h10" />
        <path d="M7.5 12h7" />
        <path d="M7.5 18.5h4.5" />
      </svg>
    </span>
  )
}
