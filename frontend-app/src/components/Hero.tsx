import { useLayoutEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import BrandGlyph from './BrandGlyph'
import ForensicWorld from './ForensicWorld'

gsap.registerPlugin(ScrollTrigger)

const navItems = [
    { label: 'Story', href: '#home' },
    { label: 'Software', href: '#analyze' },
    { label: 'Validation', href: '#performance' },
    { label: 'Research', href: '#research' },
] as const

const stages = [
    {
        eyebrow: 'Believable',
        title: 'At first glance, the image looks real.',
        body: 'That is why forged images slip through. Nothing obvious feels broken, so the scene still passes as authentic.',
        wordA: 'TRUST',
        wordB: 'THE FRAME',
        noteLabel: 'What you see',
        noteTitle: 'The visible story still feels consistent.',
        noteBody: 'Lighting, texture, and scene structure have not revealed the edit yet.',
    },
    {
        eyebrow: 'Suspicion',
        title: 'Then the evidence starts disagreeing with the scene.',
        body: 'A copied region, a splice seam, or a noise mismatch begins to show where the image was altered.',
        wordA: 'READ',
        wordB: 'THE TRACE',
        noteLabel: 'What breaks',
        noteTitle: 'The image starts contradicting itself.',
        noteBody: 'Copy-move geometry, splice seams, and sensor residue begin surfacing beneath the polished surface.',
    },
    {
        eyebrow: 'Proof',
        title: 'Now the software turns suspicion into proof.',
        body: 'ForensicLens classifies the image as Authentic, Copy-Move, or Spliced and returns the evidence behind the decision.',
        wordA: 'REVIEW',
        wordB: 'THE PROOF',
        noteLabel: 'What you get',
        noteTitle: 'Suspicion becomes something you can inspect.',
        noteBody: 'The software returns a verdict, evidence overlays, and calibrated confidence in one review surface.',
    },
] as const

const railItems = [
    { label: 'Training images', value: '143k+' },
    { label: 'Possible verdicts', value: 'Authentic / Copy-Move / Spliced' },
    { label: 'Top validation score', value: '98.91% Splicing AUROC' },
] as const

const segmentClips = [
    'polygon(0 0, 15% 0, 15% 100%, 0 100%)',
    'polygon(16% 0, 31% 0, 31% 100%, 16% 100%)',
    'polygon(32% 0, 47% 0, 47% 100%, 32% 100%)',
    'polygon(53% 0, 68% 0, 68% 100%, 53% 100%)',
    'polygon(69% 0, 84% 0, 84% 100%, 69% 100%)',
    'polygon(85% 0, 100% 0, 100% 100%, 85% 100%)',
] as const

const segmentTargets = [
    { yPercent: -112, xPercent: -3 },
    { yPercent: 106, xPercent: -1 },
    { yPercent: -94, xPercent: 2 },
    { yPercent: 92, xPercent: -2 },
    { yPercent: -108, xPercent: 2 },
    { yPercent: 116, xPercent: 4 },
] as const

type HeroPhase = 'loading' | 'transitioning' | 'ready'

interface HeroProps {
    phase?: HeroPhase
}

export default function Hero({ phase = 'loading' }: HeroProps) {
    const sectionRef = useRef<HTMLElement>(null)
    const stickyRef = useRef<HTMLDivElement>(null)
    const frameRef = useRef<HTMLDivElement>(null)
    const segmentRefs = useRef<(HTMLDivElement | null)[]>([])
    const wordRefs = useRef<(HTMLDivElement | null)[]>([])
    const copyRefs = useRef<(HTMLDivElement | null)[]>([])
    const noteRefs = useRef<(HTMLDivElement | null)[]>([])
    const curtainRefs = useRef<(HTMLDivElement | null)[]>([])
    const introPlayedRef = useRef(false)

    useLayoutEffect(() => {
        if (phase !== 'ready' || introPlayedRef.current) return

        const section = sectionRef.current
        const sticky = stickyRef.current
        const frame = frameRef.current
        if (!section || !sticky || !frame) return

        introPlayedRef.current = true

        const segments = segmentRefs.current.filter(Boolean) as HTMLDivElement[]
        const words = wordRefs.current.filter(Boolean) as HTMLDivElement[]
        const copies = copyRefs.current.filter(Boolean) as HTMLDivElement[]
        const notes = noteRefs.current.filter(Boolean) as HTMLDivElement[]
        const curtains = curtainRefs.current.filter(Boolean) as HTMLDivElement[]
        const proofCards = gsap.utils.toArray<HTMLElement>('.cinema-hero-proof')

        const revealIn = () => ({
            autoAlpha: 1,
            y: 0,
            clipPath: 'inset(0% 0% 0% 0%)',
            duration: 0.7,
            ease: 'power3.out',
        })

        const ctx = gsap.context(() => {
            gsap.set('.cinema-hero-evidence', { autoAlpha: 0.24, scale: 1.03 })
            gsap.set('.cinema-hero-grid', { opacity: 0.18 })
            gsap.set('.cinema-hero-proofrail', { autoAlpha: 0, x: 24, clipPath: 'inset(0 0 0 24%)' })
            gsap.set(proofCards, { autoAlpha: 0, y: 18 })
            gsap.set(curtains, { xPercent: (index) => (index === 0 ? -108 : 108) })
            gsap.set(words, {
                autoAlpha: 0,
                y: 18,
                clipPath: 'inset(100% 0% 0% 0%)',
            })
            gsap.set(copies, {
                autoAlpha: 0,
                y: 18,
                clipPath: 'inset(0% 0% 100% 0%)',
            })
            gsap.set(notes, {
                autoAlpha: 0,
                y: 18,
                clipPath: 'inset(0% 0% 100% 0%)',
            })
            gsap.set('.cinema-hero-progress-fill', { scaleX: 0, transformOrigin: 'left center' })
            gsap.set('.cinema-hero-step', { opacity: 0.26 })
            gsap.set(words[0], { autoAlpha: 1, y: 0, clipPath: 'inset(0% 0% 0% 0%)' })
            gsap.set(copies[0], { autoAlpha: 1, y: 0, clipPath: 'inset(0% 0% 0% 0%)' })
            gsap.set(notes[0], { autoAlpha: 1, y: 0, clipPath: 'inset(0% 0% 0% 0%)' })
            gsap.set('.cinema-hero-step-0', { opacity: 1 })

            gsap.timeline({ defaults: { ease: 'power3.out' } })
                .from('.cinema-nav-item', {
                    autoAlpha: 0,
                    y: 14,
                    duration: 0.6,
                    stagger: 0.06,
                })
                .from(frame, {
                    autoAlpha: 0,
                    y: 22,
                    scale: 0.988,
                    duration: 1,
                    ease: 'expo.out',
                }, '-=0.16')

            gsap.to('.cinema-hero-scanline', {
                xPercent: 168,
                duration: 7.2,
                repeat: -1,
                ease: 'sine.inOut',
            })

            const tl = gsap.timeline({
                scrollTrigger: {
                    trigger: section,
                    start: 'top top',
                    end: 'bottom bottom',
                    scrub: 1.08,
                    invalidateOnRefresh: true,
                },
            })

            tl.to('.cinema-hero-progress-fill', { scaleX: 0.34, duration: 1, ease: 'none' }, 0)
                .to('.cinema-hero-clean-stage', { scale: 1.015, duration: 1.12, ease: 'none' }, 0)
                .to(words[0], { yPercent: -5, duration: 1.06, ease: 'none' }, 0)
                .to(curtains[0], { xPercent: 0, duration: 0.38, ease: 'power2.out' }, 0.82)
                .to(curtains[1], { xPercent: 0, duration: 0.38, ease: 'power2.out' }, 0.82)
                .to(words[0], {
                    autoAlpha: 0,
                    y: -18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.42,
                    ease: 'power2.inOut',
                }, 0.98)
                .to(copies[0], {
                    autoAlpha: 0,
                    y: -16,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.4,
                    ease: 'power2.inOut',
                }, 1.0)
                .to(notes[0], {
                    autoAlpha: 0,
                    y: -14,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.36,
                    ease: 'power2.inOut',
                }, 1.02)
                .to('.cinema-hero-step-0', { opacity: 0.34, duration: 0.3, ease: 'power2.inOut' }, 1.0)

            segmentTargets.forEach((target, index) => {
                tl.to(segments[index], {
                    yPercent: target.yPercent,
                    xPercent: target.xPercent,
                    duration: 1.14,
                    ease: 'power3.inOut',
                }, 1.02)
            })

            tl.to('.cinema-hero-evidence', { autoAlpha: 1, scale: 1, duration: 1.12, ease: 'power2.inOut' }, 1.0)
                .to(curtains[0], { xPercent: -108, duration: 0.72, ease: 'expo.out' }, 1.18)
                .to(curtains[1], { xPercent: 108, duration: 0.72, ease: 'expo.out' }, 1.18)
                .fromTo(words[1], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(100% 0% 0% 0%)',
                }, revealIn(), 1.14)
                .fromTo(copies[1], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                }, revealIn(), 1.2)
                .fromTo(notes[1], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                }, revealIn(), 1.24)
                .to('.cinema-hero-step-1', { opacity: 1, duration: 0.36, ease: 'power2.out' }, 1.22)
                .to('.cinema-hero-progress-fill', { scaleX: 0.7, duration: 1, ease: 'none' }, 1.0)
                .to(curtains[0], { xPercent: 0, duration: 0.38, ease: 'power2.out' }, 2.0)
                .to(curtains[1], { xPercent: 0, duration: 0.38, ease: 'power2.out' }, 2.0)
                .to(words[1], {
                    autoAlpha: 0,
                    y: -18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.42,
                    ease: 'power2.inOut',
                }, 2.12)
                .to(copies[1], {
                    autoAlpha: 0,
                    y: -16,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.4,
                    ease: 'power2.inOut',
                }, 2.14)
                .to(notes[1], {
                    autoAlpha: 0,
                    y: -14,
                    clipPath: 'inset(0% 0% 100% 0%)',
                    duration: 0.36,
                    ease: 'power2.inOut',
                }, 2.16)
                .to('.cinema-hero-step-1', { opacity: 0.34, duration: 0.3, ease: 'power2.inOut' }, 2.14)
                .fromTo(words[2], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(100% 0% 0% 0%)',
                }, revealIn(), 2.2)
                .fromTo(copies[2], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                }, revealIn(), 2.24)
                .fromTo(notes[2], {
                    autoAlpha: 0,
                    y: 18,
                    clipPath: 'inset(0% 0% 100% 0%)',
                }, revealIn(), 2.28)
                .to('.cinema-hero-grid', { opacity: 0.88, duration: 0.7, ease: 'power2.out' }, 2.08)
                .to(curtains[0], { xPercent: -108, duration: 0.72, ease: 'expo.out' }, 2.26)
                .to(curtains[1], { xPercent: 108, duration: 0.72, ease: 'expo.out' }, 2.26)
                .to('.cinema-hero-proofrail', {
                    autoAlpha: 1,
                    x: 0,
                    clipPath: 'inset(0% 0% 0% 0%)',
                    duration: 0.82,
                    ease: 'power3.out',
                }, 2.32)
                .to(proofCards, {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.72,
                    ease: 'power3.out',
                    stagger: 0.08,
                }, 2.36)
                .to('.cinema-hero-step-2', { opacity: 1, duration: 0.36, ease: 'power2.out' }, 2.32)
                .to('.cinema-hero-progress-fill', { scaleX: 1, duration: 1, ease: 'none' }, 2.0)

            const mm = gsap.matchMedia()
            mm.add('(min-width: 980px)', () => {
                const frameX = gsap.quickTo(frame, 'x', { duration: 1.05, ease: 'power3.out' })
                const frameY = gsap.quickTo(frame, 'y', { duration: 1.05, ease: 'power3.out' })
                const rotateX = gsap.quickTo(frame, 'rotationX', { duration: 1.05, ease: 'power3.out' })
                const rotateY = gsap.quickTo(frame, 'rotationY', { duration: 1.05, ease: 'power3.out' })

                const handleMove = (event: MouseEvent) => {
                    const bounds = sticky.getBoundingClientRect()
                    const x = (event.clientX - bounds.left) / bounds.width - 0.5
                    const y = (event.clientY - bounds.top) / bounds.height - 0.5

                    frameX(x * 10)
                    frameY(y * 6)
                    rotateX(y * -3)
                    rotateY(x * 3.8)
                }

                const handleLeave = () => {
                    frameX(0)
                    frameY(0)
                    rotateX(0)
                    rotateY(0)
                }

                sticky.addEventListener('mousemove', handleMove)
                sticky.addEventListener('mouseleave', handleLeave)

                return () => {
                    sticky.removeEventListener('mousemove', handleMove)
                    sticky.removeEventListener('mouseleave', handleLeave)
                }
            })
        }, section)

        return () => ctx.revert()
    }, [phase])

    const phaseClass = phase === 'ready'
        ? 'is-ready'
        : phase === 'transitioning'
            ? 'is-transitioning'
            : 'is-loading'

    return (
        <section
            id="home"
            ref={sectionRef}
            className={`cinema-hero-shell ${phaseClass}`.trim()}
            style={{ minHeight: '360vh' }}
        >
            <nav className="cinema-nav">
                <a href="#home" className="cinema-nav-brand cinema-nav-item">
                    <BrandGlyph className="cinema-nav-glyph" />
                        <span className="cinema-nav-copy">
                            <strong>ForensicLens</strong>
                            <span>image authenticity research software</span>
                        </span>
                    </a>

                <div className="cinema-nav-links cinema-nav-item">
                    {navItems.map((item) => (
                        <a key={item.label} href={item.href}>
                            {item.label}
                        </a>
                    ))}
                </div>

                <a href="#analyze" className="cinema-nav-cta cinema-nav-item">Start analysis</a>
            </nav>

            <div ref={stickyRef} className="cinema-hero-sticky">
                <div ref={frameRef} className="cinema-hero-frame">
                    <div className="cinema-hero-axis">
                        <span>Believable</span>
                        <span>Hidden residue</span>
                        <span>Review surface</span>
                    </div>

                    <div className="cinema-hero-layout">
                        <aside className="cinema-hero-rail cinema-hero-rail-left">
                            <div className="cinema-hero-copytrack">
                                {stages.map((stage, index) => (
                                    <div
                                        key={stage.eyebrow}
                                        ref={(element) => { copyRefs.current[index] = element }}
                                        className={`cinema-hero-copy cinema-hero-copy-${index}`}
                                    >
                                        <span>{stage.eyebrow}</span>
                                        <h1>{stage.title}</h1>
                                        <p>{stage.body}</p>
                                    </div>
                                ))}
                            </div>
                        </aside>

                        <div className="cinema-hero-stage-column">
                            <div className="cinema-hero-scene">
                                <div className="cinema-hero-evidence">
                                    <ForensicWorld className="cinema-hero-evidence-art" variant="evidence" />
                                </div>

                                <div className="cinema-hero-clean-stage">
                                    {segmentClips.map((clip, index) => (
                                        <div
                                            key={clip}
                                            ref={(element) => { segmentRefs.current[index] = element }}
                                            className={`cinema-hero-segment cinema-hero-segment-${index + 1}`}
                                            style={{ clipPath: clip }}
                                        >
                                            <ForensicWorld className="cinema-hero-clean-art" variant="clean" />
                                        </div>
                                    ))}
                                </div>

                                <div
                                    ref={(element) => { curtainRefs.current[0] = element }}
                                    className="cinema-hero-curtain cinema-hero-curtain-left"
                                />
                                <div
                                    ref={(element) => { curtainRefs.current[1] = element }}
                                    className="cinema-hero-curtain cinema-hero-curtain-right"
                                />
                                <div className="cinema-hero-grid" />
                                <div className="cinema-hero-scanline" />
                                <div className="cinema-hero-vignette" />
                            </div>

                            <div className="cinema-hero-wordstage" aria-hidden="true">
                                {stages.map((stage, index) => (
                                    <div
                                        key={stage.wordA}
                                        ref={(element) => { wordRefs.current[index] = element }}
                                        className={`cinema-hero-word cinema-hero-word-${index}`}
                                    >
                                        <span>{stage.wordA}</span>
                                        <span>{stage.wordB}</span>
                                    </div>
                                ))}
                            </div>

                            <div className="cinema-hero-caption">Every believable edit leaves evidence.</div>
                        </div>

                        <aside className="cinema-hero-rail cinema-hero-rail-right">
                            <div className="cinema-hero-note-track">
                                {stages.map((stage, index) => (
                                    <div
                                        key={stage.noteLabel}
                                        ref={(element) => { noteRefs.current[index] = element }}
                                        className={`cinema-hero-note cinema-hero-note-${index}`}
                                    >
                                        <span>{stage.noteLabel}</span>
                                        <h2>{stage.noteTitle}</h2>
                                        <p>{stage.noteBody}</p>
                                    </div>
                                ))}
                            </div>

                            <div className="cinema-hero-proofrail">
                                {railItems.map((item) => (
                                    <div key={item.label} className="cinema-hero-proof">
                                        <span>{item.label}</span>
                                        <strong>{item.value}</strong>
                                    </div>
                                ))}
                            </div>
                        </aside>
                    </div>

                    <div className="cinema-hero-footer">
                        <div className="cinema-hero-steps">
                            {stages.map((stage, index) => (
                                <div key={stage.eyebrow} className={`cinema-hero-step cinema-hero-step-${index}`}>
                                    <span>{stage.eyebrow}</span>
                                </div>
                            ))}
                        </div>
                        <div className="cinema-hero-progress">
                            <div className="cinema-hero-progress-track">
                                <div className="cinema-hero-progress-fill" />
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </section>
    )
}
