import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

type Metric = {
    label: string
    value: number
    note: string
    tone: 'cream' | 'ice' | 'violet' | 'acid'
    invert?: boolean
}

const metrics: Metric[] = [
    { label: 'Splicing AUROC', value: 98.91, note: 'strongest result in the evaluation run', tone: 'cream' },
    { label: 'Copy-Move AUROC', value: 98.3, note: 'reliably catches duplicated regions', tone: 'ice' },
    { label: 'Confidence Surface', value: 97.21, note: 'typical confidence on the featured case', tone: 'violet' },
    { label: 'Authentic FPR', value: 4.19, note: 'lower is better', tone: 'acid', invert: true },
]

const evidenceCards = [
    { label: 'Training Corpus', value: '143k+', detail: 'images used to train the model' },
    { label: 'Benchmarks', value: '05', detail: 'held-out validation sets used for evaluation' },
    { label: 'Fusion Streams', value: '04', detail: 'signals combined before each verdict' },
    { label: 'Best Epoch', value: '08', detail: 'checkpoint with the best validation score' },
] as const

const pillars = [
    {
        title: 'Scene reasoning',
        body: 'Checks whether the image still makes sense as a whole, not just at the texture level.',
    },
    {
        title: 'Noise residuals',
        body: 'Looks for sensor and compression patterns that forged regions struggle to preserve.',
    },
    {
        title: 'Copy-move geometry',
        body: 'Matches the frame against itself to find duplicated patches and repeated structure.',
    },
    {
        title: 'Evidence overlays',
        body: 'Returns masks, attention maps, and confidence so the verdict stays easy to review.',
    },
] as const

export default function ModelPerformance() {
    const sectionRef = useRef<HTMLElement>(null)
    const valueRef = useRef<HTMLSpanElement>(null)

    useEffect(() => {
        const section = sectionRef.current
        const value = valueRef.current
        if (!section || !value) return

        const ctx = gsap.context(() => {
            gsap.set('.atlas-validation-reveal', { autoAlpha: 0, y: 28 })
            gsap.set('.atlas-validation-meter-fill', { scaleX: 0, transformOrigin: 'left center' })

            gsap.timeline({
                scrollTrigger: {
                    trigger: section,
                    start: 'top 70%',
                    once: true,
                },
            })
                .to('.atlas-validation-reveal', {
                    autoAlpha: 1,
                    y: 0,
                    stagger: 0.08,
                    duration: 0.68,
                    ease: 'power3.out',
                })
                .to('.atlas-validation-meter-fill', {
                    scaleX: 1,
                    stagger: 0.08,
                    duration: 0.9,
                    ease: 'power3.out',
                }, '-=0.48')
                .fromTo(value, {
                    textContent: 0,
                }, {
                    textContent: 98.91,
                    duration: 1.5,
                    ease: 'power3.out',
                    snap: { textContent: 0.01 },
                    onUpdate: function onUpdate() {
                        value.textContent = `${Number(value.textContent).toFixed(2)}`
                    },
                }, '-=0.82')
        }, section)

        return () => ctx.revert()
    }, [])

    return (
        <section id="performance" ref={sectionRef} className="atlas-validation-shell">
            <div className="atlas-section-head atlas-validation-heading atlas-validation-reveal">
                <span>Validation results</span>
                <h2>The model performs best where subtle edits are hardest to spot.</h2>
                <p>
                    Splicing is the strongest result in the evaluation run, and the rest of the metrics show
                    how dependable the model is across the full task.
                </p>
            </div>

            <div className="atlas-validation-frame">
                <div className="atlas-validation-primary atlas-validation-reveal">
                    <span className="atlas-chip">Best result</span>
                    <div className="atlas-validation-big">
                        <span ref={valueRef}>0.00</span>
                        <small>%</small>
                    </div>
                    <h3>Splicing AUROC</h3>
                    <p>
                        Splicing detection is the strongest score in the evaluation run,
                        which makes it the clearest proof point for the model.
                    </p>

                    <div className="atlas-validation-meter-stack">
                        {metrics.map((metric) => {
                            const width = metric.invert ? 100 - metric.value : metric.value
                            return (
                                <div key={metric.label} className="atlas-validation-meter">
                                    <div className="atlas-validation-meter-top">
                                        <span>{metric.label}</span>
                                        <strong>{metric.value.toFixed(2)}%</strong>
                                    </div>
                                    <div className="atlas-validation-meter-track">
                                        <div
                                            className={`atlas-validation-meter-fill tone-${metric.tone}`}
                                            style={{ width: `${width}%` }}
                                        />
                                    </div>
                                    <small>{metric.note}</small>
                                </div>
                            )
                        })}
                    </div>
                </div>

                <div className="atlas-validation-side">
                    {evidenceCards.map((card) => (
                        <article key={card.label} className="atlas-validation-card atlas-validation-reveal">
                            <span>{card.label}</span>
                            <strong>{card.value}</strong>
                            <p>{card.detail}</p>
                        </article>
                    ))}
                </div>
            </div>

            <div className="atlas-validation-pillars">
                {pillars.map((pillar) => (
                    <article key={pillar.title} className="atlas-validation-pillar atlas-validation-reveal">
                        <span className="atlas-chip">Evidence layer</span>
                        <h3>{pillar.title}</h3>
                        <p>{pillar.body}</p>
                    </article>
                ))}
            </div>
        </section>
    )
}
