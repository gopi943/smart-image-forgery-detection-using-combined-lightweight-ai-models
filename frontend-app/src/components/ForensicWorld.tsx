import { useId } from 'react'

type Variant = 'clean' | 'suspicion' | 'fracture' | 'evidence' | 'software'

interface ForensicWorldProps {
    className?: string
    variant?: Variant
}

export default function ForensicWorld({ className = '', variant = 'clean' }: ForensicWorldProps) {
    const skyId = useId()
    const surfaceId = useId()
    const photoId = useId()
    const glowId = useId()
    const panelId = useId()

    const showSuspicion = variant === 'suspicion' || variant === 'fracture' || variant === 'evidence' || variant === 'software'
    const showFracture = variant === 'fracture' || variant === 'evidence' || variant === 'software'
    const showEvidence = variant === 'evidence' || variant === 'software'
    const showSoftware = variant === 'software'

    return (
        <svg
            className={`atlas-world ${className}`.trim()}
            data-variant={variant}
            viewBox="0 0 1200 760"
            fill="none"
            aria-hidden="true"
        >
            <defs>
                <linearGradient id={skyId} x1="600" y1="0" x2="600" y2="760" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#182038" />
                    <stop offset="58%" stopColor="#0E1323" />
                    <stop offset="100%" stopColor="#08090D" />
                </linearGradient>
                <linearGradient id={surfaceId} x1="154" y1="118" x2="1038" y2="652" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor="#20263A" />
                    <stop offset="55%" stopColor="#131723" />
                    <stop offset="100%" stopColor="#0A0B10" />
                </linearGradient>
                <linearGradient id={photoId} x1="600" y1="158" x2="600" y2="520" gradientUnits="userSpaceOnUse">
                    <stop offset="0%" stopColor={variant === 'clean' ? '#8390D9' : '#5B67BE'} />
                    <stop offset="60%" stopColor={variant === 'clean' ? '#1B2039' : '#171629'} />
                    <stop offset="100%" stopColor="#0A0D12" />
                </linearGradient>
                <radialGradient id={glowId} cx="0" cy="0" r="1" gradientUnits="userSpaceOnUse" gradientTransform="translate(600 128) rotate(90) scale(180 320)">
                    <stop offset="0%" stopColor="#F8F0D8" stopOpacity="0.36" />
                    <stop offset="100%" stopColor="#F8F0D8" stopOpacity="0" />
                </radialGradient>
                <linearGradient id={panelId} x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stopColor="#F8F0D8" />
                    <stop offset="45%" stopColor="#9EDAF3" />
                    <stop offset="100%" stopColor="#B585FF" />
                </linearGradient>
            </defs>

            <rect width="1200" height="760" fill={`url(#${skyId})`} />
            <rect width="1200" height="760" fill={`url(#${glowId})`} />

            <g opacity="0.12">
                <path d="M0 166C176 124 336 124 512 150C702 180 906 172 1200 120V0H0V166Z" fill="#F8F0D8" />
            </g>

            <g opacity="0.38">
                <path d="M0 426C140 372 256 352 396 364C522 376 632 420 760 420C884 420 1034 364 1200 332V760H0V426Z" fill="#0B1020" />
                <path d="M0 486C172 442 336 454 472 494C588 526 700 552 826 552C966 552 1072 508 1200 470V760H0V486Z" fill="#12172A" />
            </g>

            <g className="atlas-world-surface">
                <rect x="74" y="108" width="1052" height="566" rx="34" fill={`url(#${surfaceId})`} stroke="rgba(248,240,216,0.1)" />
                <rect x="136" y="158" width="928" height="430" rx="26" fill={`url(#${photoId})`} stroke="rgba(248,240,216,0.08)" />
            </g>

            <g className="atlas-world-photo-scene" opacity="0.96">
                <path d="M168 520C282 462 404 428 530 438C652 448 750 498 866 500C946 500 1010 478 1032 466V588H168V520Z" fill="#131925" />
                <path d="M168 540C262 516 346 518 450 548C532 570 628 604 730 604C842 604 954 570 1032 538V588H168V540Z" fill="#18231B" />
                <path d="M220 520C280 500 328 492 392 500C458 510 526 542 578 540C640 538 710 500 774 492C842 482 922 496 996 520" stroke="rgba(248,240,216,0.14)" strokeWidth="2" />
                <circle cx="854" cy="214" r="56" fill="rgba(248,240,216,0.14)" />
                <circle cx="854" cy="214" r="92" fill="rgba(248,240,216,0.06)" />
            </g>

            <g className="atlas-world-frame-columns" opacity="0.95">
                <rect x="206" y="216" width="106" height="354" rx="32" fill="#0A0B10" />
                <rect x="888" y="188" width="86" height="404" rx="28" fill="#0A0B10" />
                <rect x="368" y="204" width="430" height="288" rx="28" fill="rgba(248,240,216,0.05)" stroke="rgba(248,240,216,0.12)" />
                <rect x="418" y="248" width="332" height="200" rx="20" fill="rgba(158,218,243,0.08)" stroke="rgba(248,240,216,0.08)" />
            </g>

            <g className="atlas-world-seam" opacity={showSuspicion ? 1 : 0} style={{ transition: 'opacity 420ms ease' }}>
                <path d="M726 186L698 248L724 308L690 366L716 430L682 498L700 564" stroke="rgba(248,240,216,0.36)" strokeWidth="2" strokeDasharray="10 10" />
            </g>

            <g className="atlas-world-duplicate" opacity={showSuspicion ? 0.92 : 0} style={{ transition: 'opacity 420ms ease' }}>
                <rect x="760" y="246" width="138" height="104" rx="22" fill="rgba(248,240,216,0.06)" stroke="rgba(248,240,216,0.12)" />
                <rect x="772" y="258" width="114" height="80" rx="18" fill="rgba(158,218,243,0.12)" />
            </g>

            <g className="atlas-world-fracture-panels" opacity={showFracture ? 1 : 0} style={{ transition: 'opacity 420ms ease' }}>
                <rect x="174" y="184" width="112" height="54" rx="14" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="912" y="214" width="128" height="62" rx="14" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="860" y="452" width="142" height="78" rx="16" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="174" y="184" width="112" height="54" rx="14" fill={`url(#${panelId})`} opacity="0.08" />
                <rect x="912" y="214" width="128" height="62" rx="14" fill={`url(#${panelId})`} opacity="0.08" />
            </g>

            <g className="atlas-world-evidence-boxes" opacity={showEvidence ? 1 : 0} style={{ transition: 'opacity 420ms ease' }}>
                <rect x="420" y="248" width="332" height="200" rx="20" stroke="#F8F0D8" strokeOpacity="0.24" />
                <rect x="778" y="260" width="104" height="72" rx="18" stroke="#B585FF" strokeOpacity="0.46" />
                <rect x="320" y="454" width="154" height="96" rx="22" stroke="#9EDAF3" strokeOpacity="0.42" />
                <path d="M474 502C542 472 618 464 692 480" stroke="#9EDAF3" strokeOpacity="0.32" />
                <path d="M782 332C810 354 834 392 846 438" stroke="#B585FF" strokeOpacity="0.32" />
            </g>

            <g className="atlas-world-software-bars" opacity={showSoftware ? 1 : 0} style={{ transition: 'opacity 420ms ease' }}>
                <rect x="156" y="606" width="282" height="28" rx="14" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="462" y="606" width="274" height="28" rx="14" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="764" y="606" width="260" height="28" rx="14" fill="#111620" stroke="rgba(248,240,216,0.1)" />
                <rect x="176" y="616" width="196" height="8" rx="4" fill="#9EDAF3" opacity="0.8" />
                <rect x="482" y="616" width="154" height="8" rx="4" fill="#D6FF66" opacity="0.8" />
                <rect x="784" y="616" width="194" height="8" rx="4" fill="#B585FF" opacity="0.8" />
            </g>

            <g className="atlas-world-curves" opacity="0.42">
                <path d="M316 626C430 552 564 524 728 544C856 558 950 612 1018 650" stroke="rgba(248,240,216,0.18)" strokeWidth="3" />
                <path d="M230 672C410 566 596 538 812 594" stroke="rgba(248,240,216,0.08)" strokeWidth="2" />
            </g>

            <g className="atlas-world-operator" opacity="0.96">
                <path d="M904 760C888 692 892 638 936 602C980 566 1056 602 1106 682L1138 760H904Z" fill="#171A21" />
                <path d="M960 596C998 574 1048 588 1074 624C1090 650 1094 686 1086 718C1060 690 1046 674 1016 666C990 658 968 658 946 672C934 646 938 614 960 596Z" fill="#222733" />
                <path d="M944 706C978 686 1032 690 1080 722V760H938L944 706Z" fill="#2D3442" />
            </g>
        </svg>
    )
}
