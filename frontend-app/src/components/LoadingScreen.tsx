import { useLayoutEffect, useRef } from 'react'
import gsap from 'gsap'
import BrandGlyph from './BrandGlyph'
import ForensicWorld from './ForensicWorld'

const stages = [
    { code: '01', label: 'Analyze' },
    { code: '02', label: 'Detect' },
    { code: '03', label: 'Localize' },
    { code: '04', label: 'Verify' },
] as const

interface Props {
    onComplete: () => void
}

export default function LoadingScreen({ onComplete }: Props) {
    const rootRef = useRef<HTMLDivElement>(null)
    const fillRef = useRef<HTMLDivElement>(null)
    const codeRef = useRef<HTMLSpanElement>(null)
    const numberRef = useRef<HTMLElement>(null)
    const stepRefs = useRef<(HTMLSpanElement | null)[]>([])
    const completedRef = useRef(false)

    useLayoutEffect(() => {
        const previousOverflow = document.body.style.overflow
        document.body.style.overflow = 'hidden'

        return () => {
            document.body.style.overflow = previousOverflow
        }
    }, [])

    useLayoutEffect(() => {
        const root = rootRef.current
        const fill = fillRef.current
        const code = codeRef.current
        const number = numberRef.current
        if (!root || !fill || !code || !number) return

        const progressState = { value: 0 }
        const steps = stepRefs.current.filter(Boolean) as HTMLSpanElement[]
        let activeIndex = 0

        const setStage = (index: number) => {
            if (index === activeIndex) return

            steps.forEach((step, stepIndex) => {
                step.classList.toggle('is-active', stepIndex === index)
                step.classList.toggle('is-complete', stepIndex < index)
            })

            activeIndex = index
        }

        steps.forEach((step, index) => {
            step.classList.toggle('is-active', index === 0)
            step.classList.toggle('is-complete', false)
        })

        const ctx = gsap.context(() => {
            gsap.set(fill, { scaleX: 0, transformOrigin: 'left center' })
            gsap.set('.case-loader-mark-shell', { autoAlpha: 0, scale: 0.9, y: 18 })
            gsap.set('.case-loader-glyph-solid', { autoAlpha: 0, scale: 0.965, transformOrigin: '50% 50%' })
            gsap.set('.case-loader-glyph-outline, .case-loader-portal, .case-loader-bottom, .case-loader-brand', {
                autoAlpha: 0,
                y: 10,
            })
            gsap.set('.case-loader-world', { scale: 1.04, transformOrigin: '50% 50%' })

            gsap.timeline({ defaults: { ease: 'power3.out' } })
                .to('.case-loader-mark-shell', {
                    autoAlpha: 1,
                    scale: 1,
                    y: 0,
                    duration: 0.95,
                    ease: 'expo.out',
                }, 0)
                .to('.case-loader-glyph-solid', {
                    autoAlpha: 1,
                    scale: 1,
                    duration: 0.84,
                }, 0.05)
                .to('.case-loader-brand, .case-loader-bottom', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.58,
                    stagger: 0.04,
                }, 0.18)
                .to('.case-loader-portal, .case-loader-glyph-outline', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.76,
                }, 0.34)
                .to('.case-loader-glyph-solid', {
                    autoAlpha: 0.16,
                    duration: 0.5,
                }, 0.54)

            gsap.to('.case-loader-world', {
                scale: 1.08,
                xPercent: -1.6,
                yPercent: 1.2,
                duration: 5.2,
                repeat: -1,
                yoyo: true,
                ease: 'sine.inOut',
            })

            gsap.to('.case-loader-aperture', {
                rotation: 360,
                duration: 18,
                repeat: -1,
                ease: 'none',
                transformOrigin: '50% 50%',
            })

            gsap.to(progressState, {
                value: 100,
                delay: 0.12,
                duration: 4.15,
                ease: 'power2.inOut',
                onUpdate: () => {
                    const next = Math.round(progressState.value)
                    const ratio = next / 100
                    const stageIndex = Math.min(stages.length - 1, Math.floor(Math.min(ratio, 0.999) * stages.length))

                    gsap.set(fill, { scaleX: ratio })
                    code.textContent = stages[stageIndex].code
                    number.textContent = String(next).padStart(3, '0')
                    setStage(stageIndex)
                },
                onComplete: () => {
                    setStage(stages.length - 1)

                    if (completedRef.current) return
                    completedRef.current = true

                    gsap.timeline({ delay: 0.08, onComplete })
                        .to('.case-loader-bottom, .case-loader-brand', {
                            autoAlpha: 0,
                            y: -8,
                            duration: 0.24,
                            ease: 'power2.in',
                        }, 0)
                        .to('.case-loader-mark-shell', {
                            scale: 8.4,
                            autoAlpha: 0,
                            duration: 1.02,
                            ease: 'expo.inOut',
                        }, 0.05)
                        .to('.case-loader-portal', {
                            scale: 1.22,
                            duration: 1.02,
                            ease: 'expo.inOut',
                        }, 0.05)
                        .to(root, {
                            autoAlpha: 0,
                            duration: 0.18,
                            ease: 'none',
                        }, 0.82)
                },
            })
        }, root)

        return () => ctx.revert()
    }, [onComplete])

    return (
        <div ref={rootRef} className="case-loader" aria-live="polite">
            <div className="case-loader-noise" />
            <div className="case-loader-corners" />

            <div className="case-loader-brand">
                <span>ForensicLens</span>
            </div>

            <div className="case-loader-center">
                <div className="case-loader-mark-shell" aria-hidden="true">
                    <div className="case-loader-aperture" />
                    <div className="case-loader-portal">
                        <div className="case-loader-portal-mask">
                            <ForensicWorld className="case-loader-world" variant="suspicion" />
                        </div>
                    </div>
                    <BrandGlyph className="case-loader-glyph-outline" mode="portal" />
                    <BrandGlyph className="case-loader-glyph-solid" mode="solid" />
                </div>
            </div>

            <footer className="case-loader-bottom">
                <div className="case-loader-sequence" aria-hidden="true">
                    {stages.map((stage, index) => (
                        <span
                            key={stage.code}
                            ref={(element) => { stepRefs.current[index] = element }}
                            className={`case-loader-step ${index === 0 ? 'is-active' : ''}`.trim()}
                        >
                            {stage.label}
                        </span>
                    ))}
                </div>

                <div className="case-loader-progress">
                    <div className="case-loader-progress-track">
                        <div ref={fillRef} className="case-loader-progress-fill" />
                    </div>
                    <div className="case-loader-progress-meta">
                        <span ref={codeRef}>{stages[0].code}</span>
                        <strong ref={numberRef}>000</strong>
                    </div>
                </div>
            </footer>
        </div>
    )
}
