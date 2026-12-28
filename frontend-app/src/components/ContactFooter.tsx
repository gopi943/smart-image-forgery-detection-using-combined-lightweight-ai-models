import { useEffect, useRef } from 'react'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'
import BrandGlyph from './BrandGlyph'
import ForensicWorld from './ForensicWorld'

gsap.registerPlugin(ScrollTrigger)

const links = [
    { label: 'Home', href: '#home' },
    { label: 'Story', href: '#home' },
    { label: 'Software', href: '#analyze' },
    { label: 'Research', href: '#research' },
] as const

const footerFacts = [
    { label: 'Stage', value: 'Research prototype' },
    { label: 'Outputs', value: 'Verdict, confidence, overlays' },
    { label: 'Training set', value: '143k+ images' },
] as const

export default function ContactFooter() {
    const footerRef = useRef<HTMLElement>(null)

    useEffect(() => {
        const footer = footerRef.current
        if (!footer) return

        const ctx = gsap.context(() => {
            gsap.set('.atlas-footer-copy, .atlas-footer-side, .atlas-footer-meta', {
                autoAlpha: 0,
                y: 30,
            })

            gsap.timeline({
                scrollTrigger: {
                    trigger: footer,
                    start: 'top 74%',
                    once: true,
                },
            })
                .to('.atlas-footer-copy', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.84,
                    ease: 'power3.out',
                })
                .to('.atlas-footer-side', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.78,
                    ease: 'power3.out',
                }, '-=0.44')
                .to('.atlas-footer-meta', {
                    autoAlpha: 1,
                    y: 0,
                    duration: 0.64,
                    ease: 'power3.out',
                }, '-=0.34')
        }, footer)

        return () => ctx.revert()
    }, [])

    return (
        <footer ref={footerRef} className="atlas-footer">
            <div className="atlas-footer-frame">
                <div className="atlas-footer-world">
                    <ForensicWorld className="atlas-footer-world-art" variant="software" />
                    <div className="atlas-footer-shade" />
                </div>

                <div className="atlas-footer-layout">
                    <div className="atlas-footer-copy">
                        <div className="atlas-footer-head">
                            <BrandGlyph className="atlas-footer-glyph" />
                            <span className="atlas-chip">Ready to test a frame?</span>
                        </div>

                        <div className="atlas-footer-copy-main">
                            <h2>Upload an image. Review the evidence behind the result.</h2>
                            <p>
                                ForensicLens helps you check whether an image is authentic, copy-moved, or spliced,
                                then returns the evidence behind that decision in one place.
                            </p>
                        </div>

                        <div className="atlas-footer-actions">
                            <a href="#analyze" className="atlas-button atlas-button-primary">Analyze an image</a>
                            <a href="#home" className="atlas-button atlas-button-secondary">Back to top</a>
                        </div>
                    </div>

                    <aside className="atlas-footer-side">
                        <div className="atlas-footer-side-card">
                            <span className="atlas-chip">Why this matters</span>
                            <h3>A clear verdict is only useful when the evidence is readable.</h3>
                            <p>
                                Every screen returns to the same objective: findings that can be checked,
                                shared, and defended with evidence.
                            </p>
                        </div>

                        <div className="atlas-footer-facts">
                            {footerFacts.map((fact) => (
                                <div key={fact.label} className="atlas-footer-fact">
                                    <strong>{fact.label}</strong>
                                    <span>{fact.value}</span>
                                </div>
                            ))}
                        </div>
                    </aside>
                </div>

                <div className="atlas-footer-meta">
                    <div className="atlas-footer-links">
                        {links.map((link) => (
                            <a key={link.label} href={link.href}>{link.label}</a>
                        ))}
                    </div>
                    <span>Research interface for image authenticity, copy-move, and splicing detection.</span>
                </div>
            </div>
        </footer>
    )
}
