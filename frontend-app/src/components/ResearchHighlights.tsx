import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

const papers = [
    {
        number: '01',
        tag: 'Architecture',
        title: 'Multiple evidence streams, one verdict',
        summary: 'The model blends scene understanding, noise residuals, duplicate matching, and context reasoning so it does not rely on one fragile clue.',
    },
    {
        number: '02',
        tag: 'Noise stream',
        title: 'BayarConv noise residuals',
        summary: 'A constrained convolution layer suppresses obvious image content and exposes the subtle residue forged regions struggle to preserve.',
    },
    {
        number: '03',
        tag: 'Copy-move',
        title: 'Self-correlation matching',
        summary: 'The frame is matched against itself so duplicated blocks, repeated textures, and clone trails become measurable evidence.',
    },
    {
        number: '04',
        tag: 'Semantic context',
        title: 'Scene reasoning with CLIP features',
        summary: 'A frozen context encoder checks whether the image still makes sense as a whole, catching edits that look local but fail at the scene level.',
    },
    {
        number: '05',
        tag: 'Research scope',
        title: 'Research prototype, not production software',
        summary: 'This project comes from a research paper. The interface is designed to explain the method clearly, not to present it as production software.',
    },
] as const

export default function ResearchHighlights() {
    const sectionRef = useRef<HTMLElement>(null)

    useEffect(() => {
        const section = sectionRef.current
        if (!section) return

        const ctx = gsap.context(() => {
            gsap.set('.atlas-research-heading', { autoAlpha: 0, y: 28 })
            gsap.set('.atlas-research-divider', { scaleX: 0, transformOrigin: 'left center' })
            gsap.set('.atlas-research-card', { autoAlpha: 0, y: 28 })

            gsap.timeline({
                scrollTrigger: {
                    trigger: section,
                    start: 'top 72%',
                    once: true,
                },
            })
                .to('.atlas-research-heading', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.8,
                    ease: 'power3.out',
                })
                .to('.atlas-research-divider', {
                    scaleX: 1,
                    duration: 0.7,
                    ease: 'power3.out',
                }, '-=0.42')
                .to('.atlas-research-card', {
                    autoAlpha: 1,
                    y: 0,
                    stagger: 0.08,
                    duration: 0.66,
                    ease: 'power3.out',
                }, '-=0.28')
        }, section)

        return () => ctx.revert()
    }, [])

    return (
        <section id="research" ref={sectionRef} className="atlas-research-shell">
            <div className="atlas-section-head atlas-research-heading">
                <span>Research foundation</span>
                <h2>A research interface grounded in a real forensic method.</h2>
                <p>
                    These cards explain, in plain language, what the model is checking and why it matters.
                </p>
            </div>

            <div className="atlas-research-divider" />

            <div className="atlas-research-board">
                {papers.map((paper, index) => (
                    <article key={paper.title} className={`atlas-research-card atlas-research-card-${index + 1}`.trim()}>
                        <div className="atlas-research-card-top">
                            <span>{paper.tag}</span>
                            <strong>{paper.number}</strong>
                        </div>
                        <h3>{paper.title}</h3>
                        <p>{paper.summary}</p>
                    </article>
                ))}
            </div>
        </section>
    )
}
