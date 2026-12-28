import { useId } from 'react'

interface BrandGlyphProps {
    className?: string
    mode?: 'solid' | 'portal'
}

export default function BrandGlyph({ className = '', mode = 'solid' }: BrandGlyphProps) {
    const clipId = useId()

    return (
        <svg
            className={`atlas-glyph ${className}`.trim()}
            viewBox="0 0 260 260"
            fill="none"
            aria-hidden="true"
        >
            <defs>
                <clipPath id={clipId}>
                    <path d="M28 240V56C28 30 44 16 70 16H114L150 52L130 76L102 48H78C61 48 52 57 52 74V240H28Z" />
                    <path d="M232 240V56C232 30 216 16 190 16H146L110 52L130 76L158 48H182C199 48 208 57 208 74V240H232Z" />
                </clipPath>
            </defs>

            {mode === 'solid' ? (
                <>
                    <path
                        className="atlas-glyph-side atlas-glyph-side-left"
                        d="M28 240V56C28 30 44 16 70 16H114L150 52L130 76L102 48H78C61 48 52 57 52 74V240H28Z"
                        fill="currentColor"
                    />
                    <path
                        className="atlas-glyph-side atlas-glyph-side-right"
                        d="M232 240V56C232 30 216 16 190 16H146L110 52L130 76L158 48H182C199 48 208 57 208 74V240H232Z"
                        fill="currentColor"
                    />
                    <rect className="atlas-glyph-core" x="96" y="84" width="68" height="156" fill="var(--atlas-glyph-core, #050506)" />
                </>
            ) : (
                <>
                    <path
                        className="atlas-glyph-outline atlas-glyph-outline-left"
                        d="M28 240V56C28 30 44 16 70 16H114L150 52L130 76L102 48H78C61 48 52 57 52 74V240H28Z"
                        stroke="currentColor"
                        strokeOpacity="0.9"
                    />
                    <path
                        className="atlas-glyph-outline atlas-glyph-outline-right"
                        d="M232 240V56C232 30 216 16 190 16H146L110 52L130 76L158 48H182C199 48 208 57 208 74V240H232Z"
                        stroke="currentColor"
                        strokeOpacity="0.9"
                    />
                    <rect className="atlas-glyph-core" x="96" y="84" width="68" height="156" fill="var(--atlas-glyph-core, #050506)" />
                </>
            )}
        </svg>
    )
}
