import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

const principles = [
    'LOOK WHOLE.',
    'LEAK RESIDUE.',
    'END IN PROOF.',
] as const

const streams = ['Semantic stream', 'Noise stream', 'Clone geometry', 'Localization mask', 'Calibrated confidence'] as const

export default function Stats() {
    const sectionRef = useRef<HTMLElement>(null)
    const linesRef = useRef<(HTMLHeadingElement | null)[]>([])

    useEffect(() => {
        const section = sectionRef.current
        if (!section) return

        const ctx = gsap.context(() => {
            gsap.set('.atlas-principles-line', { opacity: 0, y: 140, filter: 'blur(18px)' })
            gsap.set('.atlas-principles-copy, .atlas-principles-chip', { opacity: 0, y: 22, filter: 'blur(10px)' })

            const tl = gsap.timeline({
                scrollTrigger: {
                    trigger: section,
                    start: 'top top',
                    end: '+=2200',
                    pin: true,
                    scrub: 0.8,
                    anticipatePin: 1,
                },
            })

            principles.forEach((_, index) => {
                tl.to(linesRef.current[index], {
                    opacity: 1,
                    y: 0,
                    filter: 'blur(0px)',
                    duration: 0.8,
                    ease: 'power3.out',
                }, index * 0.9)

                if (index > 0) {
                    tl.to(linesRef.current[index - 1], {
                        opacity: 0.18,
                        duration: 0.55,
                        ease: 'power2.inOut',
                    }, index * 0.9)
                }
            })

            tl.to('.atlas-principles-copy, .atlas-principles-chip', {
                opacity: 1,
                y: 0,
                filter: 'blur(0px)',
                stagger: 0.06,
                duration: 0.6,
                ease: 'power3.out',
            }, 2.7)
        }, section)

        return () => ctx.revert()
    }, [])

    return (
        <section ref={sectionRef} className="atlas-principles-shell">
            <div className="atlas-principles-stage">
                <div className="atlas-principles-header">
                    <span>Forensic principle</span>
                    <strong>The story matters because it becomes defensible inside software.</strong>
                </div>

                <div className="atlas-principles-lines">
                    {principles.map((line, index) => (
                        <h2
                            key={line}
                            ref={(element) => { linesRef.current[index] = element }}
                            className="atlas-principles-line"
                        >
                            {line}
                        </h2>
                    ))}
                </div>

                <div className="atlas-principles-copy">
                    <p>
                        ForensicLens is not just a classifier. It is a narrative engine for evidence:
                        one layer reads what the image shows, another reads what the image hides,
                        and the final surface lets an operator inspect both stories without collapsing into dashboard noise.
                    </p>

                    <div className="atlas-principles-chiprail">
                        {streams.map((stream) => (
                            <span key={stream} className="atlas-principles-chip">{stream}</span>
                        ))}
                    </div>
                </div>
            </div>
        </section>
    )
}
