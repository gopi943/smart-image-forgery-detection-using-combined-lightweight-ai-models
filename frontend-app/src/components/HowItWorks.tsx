import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import ForensicWorld from './ForensicWorld'

gsap.registerPlugin(ScrollTrigger)

const acts = [
    {
        chapter: 'Act I',
        label: 'The visible frame',
        word: 'GLANCE',
        title: 'At first, the forgery borrows trust from an ordinary image.',
        body: 'The scene feels coherent enough that nothing asks to be questioned yet.',
        variant: 'clean',
    },
    {
        chapter: 'Act II',
        label: 'The suspicious cue',
        word: 'DOUBT',
        title: 'Then continuity starts to lean away from itself.',
        body: 'A duplicate path, impossible edge, or perfectly smooth patch begins to feel wrong before it can be explained.',
        variant: 'suspicion',
    },
    {
        chapter: 'Act III',
        label: 'The hidden residue',
        word: 'REVEAL',
        title: 'The invisible layer starts telling the second story.',
        body: 'Sensor-noise drift, splice seams, and clone geometry turn vague suspicion into readable forensic evidence.',
        variant: 'evidence',
    },
    {
        chapter: 'Act IV',
        label: 'The operator surface',
        word: 'CONTROL',
        title: 'Software turns residue into proof and control.',
        body: 'The casefile opens with confidence, localization, and a verdict that can actually be reviewed.',
        variant: 'software',
    },
] as const

export default function HowItWorks() {
    const sectionRef = useRef<HTMLElement>(null)
    const sceneRefs = useRef<(HTMLDivElement | null)[]>([])
    const copyRefs = useRef<(HTMLDivElement | null)[]>([])
    const wordRefs = useRef<(HTMLDivElement | null)[]>([])

    useEffect(() => {
        const section = sectionRef.current
        if (!section) return

        const scenes = sceneRefs.current.filter(Boolean) as HTMLDivElement[]
        const copies = copyRefs.current.filter(Boolean) as HTMLDivElement[]
        const words = wordRefs.current.filter(Boolean) as HTMLDivElement[]

        const ctx = gsap.context(() => {
            gsap.set(scenes, { autoAlpha: 0, scale: 1.06 })
            gsap.set(copies, { autoAlpha: 0, y: 26, filter: 'blur(12px)' })
            gsap.set(words, { autoAlpha: 0, y: 20, filter: 'blur(12px)' })
            gsap.set('.case-story-rail-fill', { scaleX: 0, transformOrigin: 'left center' })
            gsap.set('.case-story-step', { opacity: 0.25 })

            gsap.set(scenes[0], { autoAlpha: 1, scale: 1 })
            gsap.set(copies[0], { autoAlpha: 1, y: 0, filter: 'blur(0px)' })
            gsap.set(words[0], { autoAlpha: 1, y: 0, filter: 'blur(0px)' })
            gsap.set('.case-story-step-0', { opacity: 1 })

            const tl = gsap.timeline({
                scrollTrigger: {
                    trigger: section,
                    start: 'top top',
                    end: '+=3400',
                    pin: true,
                    scrub: 1,
                    anticipatePin: 1,
                },
            })

            tl.to('.case-story-rail-fill', { scaleX: 1, ease: 'none' }, 0)

            acts.forEach((_, index) => {
                if (index === 0) return

                const start = index

                tl.to(scenes[index - 1], {
                    autoAlpha: 0,
                    scale: 1.05,
                    duration: 0.8,
                    ease: 'power2.inOut',
                }, start)
                    .to(copies[index - 1], {
                        autoAlpha: 0,
                        y: -18,
                        filter: 'blur(12px)',
                        duration: 0.55,
                        ease: 'power2.inOut',
                    }, start)
                    .to(words[index - 1], {
                        autoAlpha: 0,
                        y: -16,
                        filter: 'blur(12px)',
                        duration: 0.55,
                        ease: 'power2.inOut',
                    }, start)
                    .to(`.case-story-step-${index - 1}`, {
                        opacity: 0.34,
                        duration: 0.4,
                        ease: 'power2.inOut',
                    }, start)
                    .fromTo(scenes[index], {
                        autoAlpha: 0,
                        scale: 1.08,
                    }, {
                        autoAlpha: 1,
                        scale: 1,
                        duration: 0.9,
                        ease: 'power3.out',
                    }, start + 0.08)
                    .fromTo(copies[index], {
                        autoAlpha: 0,
                        y: 28,
                        filter: 'blur(12px)',
                    }, {
                        autoAlpha: 1,
                        y: 0,
                        filter: 'blur(0px)',
                        duration: 0.72,
                        ease: 'power3.out',
                    }, start + 0.18)
                    .fromTo(words[index], {
                        autoAlpha: 0,
                        y: 22,
                        filter: 'blur(12px)',
                    }, {
                        autoAlpha: 1,
                        y: 0,
                        filter: 'blur(0px)',
                        duration: 0.72,
                        ease: 'power3.out',
                    }, start + 0.12)
                    .to(`.case-story-step-${index}`, {
                        opacity: 1,
                        duration: 0.42,
                        ease: 'power2.out',
                    }, start + 0.16)
            })
        }, section)

        return () => ctx.revert()
    }, [])

    return (
        <section id="story" ref={sectionRef} className="case-story-shell" style={{ minHeight: '420vh', position: 'relative' }}>
            <div className="case-story-stage">
                <div className="case-story-frame">
                    <div className="case-story-header">
                        <span>Story engine</span>
                        <strong>From visible trust to hidden proof</strong>
                    </div>

                    <div className="case-story-visual">
                        {acts.map((act, index) => (
                            <div
                                key={act.chapter}
                                ref={(element) => { sceneRefs.current[index] = element }}
                                className={`case-story-scene case-story-scene-${index + 1}`}
                            >
                                <ForensicWorld className="case-story-world" variant={act.variant} />
                                <div className="case-story-scene-shade" />
                                <div className="case-story-scene-cut case-story-scene-cut-a" />
                                <div className="case-story-scene-cut case-story-scene-cut-b" />
                                <div className="case-story-scene-cut case-story-scene-cut-c" />
                                <div className="case-story-scan" />
                            </div>
                        ))}

                        <div className="case-story-word-stack" aria-hidden="true">
                            {acts.map((act, index) => (
                                <div
                                    key={act.word}
                                    ref={(element) => { wordRefs.current[index] = element }}
                                    className="case-story-word"
                                >
                                    {act.word}
                                </div>
                            ))}
                        </div>

                        <div className="case-story-copy-stack">
                            {acts.map((act, index) => (
                                <div
                                    key={act.chapter}
                                    ref={(element) => { copyRefs.current[index] = element }}
                                    className="case-story-copy"
                                >
                                    <span>{act.chapter}</span>
                                    <strong>{act.label}</strong>
                                    <h2>{act.title}</h2>
                                    <p>{act.body}</p>
                                </div>
                            ))}
                        </div>
                    </div>

                    <div className="case-story-footer">
                        <div className="case-story-steps">
                            {acts.map((act, index) => (
                                <div key={act.chapter} className={`case-story-step case-story-step-${index}`}>
                                    <span>{act.chapter}</span>
                                    <strong>{act.label}</strong>
                                </div>
                            ))}
                        </div>

                        <div className="case-story-rail">
                            <div className="case-story-rail-track">
                                <div className="case-story-rail-fill" />
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </section>
    )
}
