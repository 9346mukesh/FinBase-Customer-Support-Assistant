function IconBase({
  size = 20,
  strokeWidth = 1.8,
  className = '',
  children,
}) {
  return (
    <svg
      className={className}
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={strokeWidth}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
      focusable="false"
    >
      {children}
    </svg>
  )
}

const BUBBLE_PATH =
  'M20 11.5a7.5 7.5 0 0 1-10.9 6.7L4 20l1.3-4.4A7.5 7.5 0 1 1 20 11.5Z'

export function ArrowUpRightIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M7 17 17 7" />
      <path d="M8 7h9v9" />
    </IconBase>
  )
}

export function ArrowUpIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M12 19V5" />
      <path d="m6 11 6-6 6 6" />
    </IconBase>
  )
}

export function ArrowRightIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M5 12h14" />
      <path d="m13 6 6 6-6 6" />
    </IconBase>
  )
}

export function PlusIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </IconBase>
  )
}

export function XIcon(props) {
  return (
    <IconBase {...props}>
      <path d="m6 6 12 12" />
      <path d="M18 6 6 18" />
    </IconBase>
  )
}

export function CheckIcon(props) {
  return (
    <IconBase {...props}>
      <path d="m5 12.5 4.3 4.3L19 7" />
    </IconBase>
  )
}

export function ChevronDownIcon(props) {
  return (
    <IconBase {...props}>
      <path d="m6 9 6 6 6-6" />
    </IconBase>
  )
}

export function FileTextIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8Z" />
      <path d="M14 3v5h5" />
      <path d="M9 13h6" />
      <path d="M9 17h4" />
    </IconBase>
  )
}

export function FilesIcon(props) {
  return (
    <IconBase {...props}>
      <rect x="8" y="8" width="12" height="12" rx="2.5" />
      <path d="M16 8V6a2 2 0 0 0-2-2H6a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2" />
    </IconBase>
  )
}

export function ShieldCheckIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M12 3 5 6v5c0 4.4 2.9 8.4 7 10 4.1-1.6 7-5.6 7-10V6l-7-3Z" />
      <path d="m9 12 2.1 2.1L15.2 10" />
    </IconBase>
  )
}

export function AlertCircleIcon(props) {
  return (
    <IconBase {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7.5v5.3" />
      <path d="M12 16.3h.01" />
    </IconBase>
  )
}

export function AlertTriangleIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M10.3 3.9 2.6 17.2A2 2 0 0 0 4.3 20h15.4a2 2 0 0 0 1.7-2.8L13.7 3.9a2 2 0 0 0-3.4 0Z" />
      <path d="M12 9v4" />
      <path d="M12 16.5h.01" />
    </IconBase>
  )
}

export function RefreshIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M20 11a8 8 0 0 0-14.6-4.5L3 9" />
      <path d="M3 4v5h5" />
      <path d="M4 13a8 8 0 0 0 14.6 4.5L21 15" />
      <path d="M21 20v-5h-5" />
    </IconBase>
  )
}

export function QuestionBubbleIcon(props) {
  return (
    <IconBase {...props}>
      <path d={BUBBLE_PATH} />
      <path d="M9.7 9.4a2.4 2.4 0 1 1 3.6 2c-.8.5-1.3 1-1.3 1.8" />
      <path d="M12 16.1h.01" />
    </IconBase>
  )
}

export function FollowUpIcon(props) {
  return (
    <IconBase {...props}>
      <path d={BUBBLE_PATH} />
      <path d="M8.5 11.5h.01" />
      <path d="M12 11.5h.01" />
      <path d="M15.5 11.5h.01" />
    </IconBase>
  )
}

export function FixedDepositsIcon(props) {
  return (
    <IconBase {...props}>
      <ellipse cx="9.8" cy="6.6" rx="6.3" ry="2.8" />
      <path d="M3.5 6.6v4.1c0 1.55 2.8 2.8 6.3 2.8 1.15 0 2.25-.13 3.2-.36" />
      <path d="M3.5 10.7v4.1c0 1.55 2.8 2.8 6.3 2.8 1.15 0 2.25-.13 3.2-.36" />
      <path d="M17.4 20v-9" />
      <path d="m14.4 14 3-3 3 3" />
    </IconBase>
  )
}

export function CreditCardIcon(props) {
  return (
    <IconBase {...props}>
      <rect x="2.5" y="5" width="19" height="14" rx="3" />
      <path d="M2.5 9.5h19" />
      <path d="M6.5 15.5h4" />
      <path d="M16.5 15.5h1" />
    </IconBase>
  )
}

export function PersonalLoanIcon(props) {
  return (
    <IconBase {...props}>
      <circle cx="12" cy="12" r="9" />
      <path d="M9 7.6h6" />
      <path d="M9 10.5h6" />
      <path d="M9 7.6c2.9 0 4.1.8 4.1 1.8 0 1-.9 1.7-3.6 1.7H9l5.3 5.9" />
    </IconBase>
  )
}

export function KycSecurityIcon(props) {
  return (
    <IconBase {...props}>
      <path d="M12 3 5 6v5c0 4.4 2.9 8.4 7 10 4.1-1.6 7-5.6 7-10V6l-7-3Z" />
      <circle cx="12" cy="10.4" r="2" />
      <path d="M8.7 16.2c.6-1.4 1.8-2.2 3.3-2.2s2.7.8 3.3 2.2" />
    </IconBase>
  )
}
