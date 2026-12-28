import { useCallback, useEffect, useRef, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { AnimatePresence, motion } from 'framer-motion'
import gsap from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

const analysisSteps = [
    'Reading sensor-noise patterns',
    'Running multi-method attribution (EigenCAM + HiResCAM)',
    'Analyzing evidence across streams',
    'Building forensic evidence overlays',
] as const

const softwareChapters = [
    { label: 'Upload', note: 'A single image enters the workflow.' },
    { label: 'Inspect', note: 'Noise, structure, and context are checked together.' },
    { label: 'Review', note: 'The verdict, overlays, and confidence come back as evidence.' },
] as const

const readStreams = [
    { code: '01', title: 'Noise residuals', detail: 'Sensor noise and compression patterns.' },
    { code: '02', title: 'Scene context', detail: 'Whether the image still makes sense as a whole.' },
    { code: '03', title: 'Copy-move geometry', detail: 'Repeated patches and duplicated structure.' },
    { code: '04', title: 'Evidence overlays', detail: 'Masks and attention maps for review.' },
] as const

const returnStreams = [
    { label: 'Verdict', value: 'Authentic / Copy-Move / Spliced', detail: 'The model classifies the uploaded image.' },
    { label: 'Confidence', value: 'Calibrated confidence score', detail: 'Shows how strongly the model supports the verdict.' },
    { label: 'Localization', value: 'Evidence map and region overlay', detail: 'Shows where suspicious regions concentrate in the frame.' },
    { label: 'Traceability', value: 'Model version, SHA, timing', detail: 'Keeps each run easy to reference and review.' },
] as const

type APIResponse = {
    analysis_id: string
    prediction: string
    confidence: number
    probabilities: { Authentic: number; CopyMove: number; Splicing: number }
    explanation: string
    summary: string
    confidence_tier: string
    inference_time_ms: number
    input_resolution: [number, number]
    model_version: string
    ela_base64: string | null
    gradcam_base64: string | null
    original_base64: string | null
    mask_base64: string | null
    sha256: string
    calibrated: boolean
    cached: boolean
    evidence?: {
        cm_probability?: number
        sp_probability?: number
        cm_raw_logit?: number
        sp_raw_logit?: number
        cm_threshold?: number
        sp_threshold?: number
    }
}

type ViewMode = 'original' | 'gradcam' | 'mask'

const VIEW_INFO: Record<ViewMode, { label: string; desc: string }> = {
    original: { label: 'Original', desc: 'Uploaded image — unmodified' },
    gradcam: { label: 'Attribution Map', desc: 'Multi-method evidence heatmap (EigenCAM + HiResCAM)' },
    mask: { label: 'Region Overlay', desc: 'Highlighted tamper region with forensic bounding' },
}

function formatPrediction(prediction: string) {
    if (prediction === 'CopyMove') return 'Copy-Move'
    if (prediction === 'Splicing') return 'Spliced'
    return 'Authentic'
}

function predictionTone(prediction: string) {
    if (prediction === 'Authentic') return 'is-authentic'
    if (prediction === 'CopyMove') return 'is-copy'
    return 'is-splice'
}

function confidenceTierInfo(tier: string) {
    if (tier === 'high') return { label: 'High', className: 'tier-high', icon: '●' }
    if (tier === 'medium') return { label: 'Medium', className: 'tier-medium', icon: '◐' }
    return { label: 'Low', className: 'tier-low', icon: '○' }
}

export default function ImageAnalyzer() {
    const [preview, setPreview] = useState<string | null>(null)
    const [file, setFile] = useState<File | null>(null)
    const [analyzing, setAnalyzing] = useState(false)
    const [stepIndex, setStepIndex] = useState(0)
    const [progress, setProgress] = useState(0)
    const [result, setResult] = useState<APIResponse | null>(null)
    const [error, setError] = useState<string | null>(null)
    const [viewMode, setViewMode] = useState<ViewMode>('original')

    const sectionRef = useRef<HTMLElement>(null)
    const storyRef = useRef<HTMLDivElement>(null)
    const stageRef = useRef<HTMLDivElement>(null)

    useEffect(() => {
        const section = sectionRef.current
        if (!section) return

        const ctx = gsap.context(() => {
            if (!result) {
                const stageFill = section.querySelector<HTMLElement>('.atlas-software-stage-fill')
                const storyBeam = section.querySelector<HTMLElement>('.atlas-software-story-beam')
                const storyFrame = section.querySelector<HTMLElement>('.atlas-software-frame')
                const readPanel = section.querySelector<HTMLElement>('.atlas-software-read-panel')
                const chapterNodes = gsap.utils.toArray<HTMLElement>('.atlas-software-chapter')

                const setFillScale = stageFill ? gsap.quickSetter(stageFill, 'scaleX') : null
                const setBeamX = storyBeam ? gsap.quickSetter(storyBeam, 'xPercent') : null
                const setBeamAlpha = storyBeam ? gsap.quickSetter(storyBeam, 'autoAlpha') : null
                const setFrameY = storyFrame ? gsap.quickSetter(storyFrame, 'yPercent') : null
                const setReadY = readPanel ? gsap.quickSetter(readPanel, 'yPercent') : null
                const setChapterOpacity = chapterNodes.map((chapter) => gsap.quickSetter(chapter, 'opacity'))

                gsap.set('.atlas-software-heading', { autoAlpha: 0, y: 28 })
                gsap.set('.atlas-software-stage-rail', { opacity: 0, y: 20 })
                gsap.set('.atlas-software-frame', { autoAlpha: 0, y: 24, scale: 0.992 })
                gsap.set('.atlas-software-process', { autoAlpha: 0, y: 22 })
                gsap.set('.atlas-software-return-panel', { autoAlpha: 0, y: 28 })
                gsap.set('.atlas-software-stage-fill', { scaleX: 0, transformOrigin: 'left center' })
                gsap.set('.atlas-software-chapter', { opacity: 0.28 })
                gsap.set('.atlas-software-chapter-0', { opacity: 1 })
                gsap.set('.atlas-software-story-beam', { autoAlpha: 0.24, xPercent: 0 })

                gsap.timeline({
                    scrollTrigger: {
                        trigger: section,
                        start: 'top 72%',
                        once: true,
                    },
                })
                    .to('.atlas-software-heading', {
                        autoAlpha: 1,
                        y: 0,
                        duration: 0.72,
                        ease: 'power3.out',
                    })
                    .to('.atlas-software-stage-rail', {
                        autoAlpha: 1,
                        y: 0,
                        duration: 0.6,
                        ease: 'power3.out',
                    }, '-=0.42')
                    .to('.atlas-software-frame', {
                        autoAlpha: 1,
                        y: 0,
                        scale: 1,
                        duration: 0.82,
                        ease: 'power3.out',
                    }, '-=0.36')

                gsap.timeline({
                    scrollTrigger: {
                        trigger: section,
                        start: 'top 48%',
                        once: true,
                    },
                })
                    .to('.atlas-software-process', {
                        autoAlpha: 1,
                        y: 0,
                        duration: 0.58,
                        stagger: 0.07,
                        ease: 'power3.out',
                    })
                    .to('.atlas-software-return-panel', {
                        autoAlpha: 1,
                        y: 0,
                        duration: 0.64,
                        ease: 'power3.out',
                    }, '-=0.22')

                ScrollTrigger.create({
                    trigger: section,
                    start: 'top 70%',
                    end: 'bottom 35%',
                    scrub: 0.9,
                    onUpdate: ({ progress }) => {
                        const fillProgress = Math.max(0.08, progress)
                        setFillScale?.(fillProgress)
                        setBeamX?.(progress * 115)
                        setBeamAlpha?.(0.16 + progress * 0.16)
                        setFrameY?.(progress * -1.1)
                        setReadY?.(progress * -1.1)

                        const chapterOpacities = [
                            progress < 0.34 ? 1 : 0.34,
                            progress >= 0.24 && progress < 0.72 ? 1 : 0.34,
                            progress >= 0.62 ? 1 : 0.34,
                        ]

                        chapterOpacities.forEach((opacity, index) => {
                            setChapterOpacity[index]?.(opacity)
                        })
                    },
                })
            } else {
                gsap.fromTo('.atlas-software-reveal', {
                    autoAlpha: 0,
                    y: 30,
                }, {
                    autoAlpha: 1,
                    y: 0,
                    stagger: 0.08,
                    duration: 0.76,
                    ease: 'power3.out',
                    scrollTrigger: {
                        trigger: section,
                        start: 'top 70%',
                        once: true,
                    },
                })
            }
        }, section)

        return () => ctx.revert()
    }, [result])

    const onDrop = useCallback((files: File[]) => {
        const nextFile = files[0]
        if (!nextFile) return

        setFile(nextFile)
        setError(null)
        setResult(null)
        setViewMode('original')

        const reader = new FileReader()
        reader.onload = () => {
            if (typeof reader.result === 'string') setPreview(reader.result)
        }
        reader.readAsDataURL(nextFile)
    }, [])

    const { getRootProps, getInputProps, isDragActive } = useDropzone({
        onDrop,
        accept: { 'image/*': ['.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'] },
        maxFiles: 1,
    })

    const runAnalysis = async () => {
        if (!file) return

        setAnalyzing(true)
        setProgress(0)
        setStepIndex(0)
        setError(null)

        let currentProgress = 0
        const interval = window.setInterval(() => {
            currentProgress += 0.8
            if (currentProgress > 90) currentProgress = 90
            setProgress(Math.min(currentProgress, 90))
            setStepIndex(Math.min(Math.floor(currentProgress / 23), analysisSteps.length - 1))
        }, 50)

        const backendStartHint = 'Cannot connect to the backend on port 8000. On Windows, start Docker Desktop, then run run.bat in the project folder or run docker compose up --build -d. Wait for http://127.0.0.1:8000/health to respond before trying again.'

        try {
            const formData = new FormData()
            formData.append('file', file)
            const response = await fetch('/api/analyze', { method: 'POST', body: formData })
            window.clearInterval(interval)

            if (!response.ok) {
                const errData = await response.json().catch(() => ({ detail: 'Server error' }))
                const detail = typeof errData?.detail === 'string' ? errData.detail : ''
                if (response.status === 503 && detail.toLowerCase().includes('model not loaded')) {
                    throw new Error('The backend is still loading the model. Wait a little longer, then try again.')
                }
                if (response.status >= 500 && !detail) {
                    throw new Error(backendStartHint)
                }
                throw new Error(detail || `HTTP ${response.status}`)
            }

            const data: APIResponse = await response.json()
            setProgress(100)
            await new Promise((resolve) => window.setTimeout(resolve, 400))
            setAnalyzing(false)
            setResult(data)
        } catch (err: unknown) {
            window.clearInterval(interval)
            setAnalyzing(false)
            setProgress(0)
            const message = err instanceof Error ? err.message : 'Analysis failed'
            const normalized = message.toLowerCase()
            const needsBackendHint = normalized.includes('failed to fetch')
                || normalized.includes('networkerror')
                || normalized.includes('cannot connect to backend')
                || normalized.includes('load failed')
                || normalized === 'server error'

            setError(needsBackendHint ? backendStartHint : message)
        }
    }

    const resetAnalysis = () => {
        setPreview(null)
        setFile(null)
        setResult(null)
        setError(null)
        setProgress(0)
        setAnalyzing(false)
        setViewMode('original')
    }

    const displayImage = (() => {
        if (!result) return preview
        if (viewMode === 'gradcam' && result.gradcam_base64) return `data:image/png;base64,${result.gradcam_base64}`
        if (viewMode === 'mask' && result.mask_base64) return `data:image/png;base64,${result.mask_base64}`
        if (viewMode === 'original' && result.original_base64) return `data:image/png;base64,${result.original_base64}`
        return preview
    })()

    const isTiff = file?.type === 'image/tiff'
        || file?.name?.toLowerCase().endsWith('.tif')
        || file?.name?.toLowerCase().endsWith('.tiff')

    const probabilityRows = result
        ? [
            { label: 'Authentic', value: result.probabilities.Authentic },
            { label: 'Copy-Move', value: result.probabilities.CopyMove },
            { label: 'Spliced', value: result.probabilities.Splicing },
        ]
        : []

    return (
        <section ref={sectionRef} id="analyze" className={`atlas-software-shell ${result ? 'has-result' : 'is-story-mode'}`.trim()}>
            {!result ? (
                <div ref={storyRef} className="atlas-software-story">
                    <div ref={stageRef} className="atlas-software-stage">
                        <div className="atlas-section-head atlas-software-heading">
                            <span>Software workflow</span>
                            <h2>Upload an image. Get a verdict you can inspect.</h2>
                            <p>
                                The model decides whether the image is Authentic, Copy-Move, or Spliced,
                                then shows the evidence behind that result.
                            </p>
                        </div>

                        <div className="atlas-software-stage-rail">
                            <div className="atlas-software-stage-steps">
                                {softwareChapters.map((chapter, index) => (
                                    <div key={chapter.label} className={`atlas-software-chapter atlas-software-chapter-${index}`}>
                                        <strong>{chapter.label}</strong>
                                        <span>{chapter.note}</span>
                                    </div>
                                ))}
                            </div>
                            <div className="atlas-software-stage-progress">
                                <div className="atlas-software-stage-track">
                                    <div className="atlas-software-stage-fill" />
                                </div>
                            </div>
                        </div>

                        <div className="atlas-software-frame atlas-software-story-frame">
                            <div className="atlas-software-story-beam" />

                            <div className="atlas-software-intake-grid">
                                <div className="atlas-software-panel atlas-software-upload">
                                    <div className="atlas-software-panel-top">
                                        <span className="atlas-chip">Upload</span>
                                        {preview && !analyzing ? (
                                            <button type="button" className="atlas-soft-button" onClick={resetAnalysis}>
                                                Clear
                                            </button>
                                        ) : null}
                                    </div>

                                    <div
                                        {...getRootProps()}
                                        className={`atlas-upload-zone ${isDragActive ? 'is-drag' : ''} ${preview ? 'has-preview' : ''}`.trim()}
                                    >
                                        <input {...getInputProps()} />

                                        {preview ? (
                                            <>
                                                <motion.div
                                                    key={file?.name || 'preview'}
                                                    initial={{ opacity: 0, scale: 0.96 }}
                                                    animate={{ opacity: 1, scale: 1 }}
                                                    transition={{ duration: 0.42 }}
                                                    className="atlas-upload-preview"
                                                >
                                                    {isTiff ? (
                                                        <div className="atlas-upload-placeholder atlas-upload-placeholder-tiff">
                                                            <strong>TIFF file selected</strong>
                                                            <span>{file?.name}</span>
                                                        </div>
                                                    ) : (
                                                        <img src={preview} alt="Upload preview" />
                                                    )}
                                                </motion.div>

                                                {analyzing ? (
                                                    <motion.div
                                                        initial={{ opacity: 0 }}
                                                        animate={{ opacity: 1 }}
                                                        className="atlas-upload-overlay"
                                                    >
                                                        <div className="atlas-upload-scan" />
                                                        <div className="atlas-upload-overlay-copy">
                                                            <div className="atlas-upload-spinner" />
                                                            <p>{analysisSteps[stepIndex]}</p>
                                                        </div>
                                                    </motion.div>
                                                ) : null}
                                            </>
                                        ) : (
                                            <div className="atlas-upload-placeholder">
                                                <strong>Drop an image here</strong>
                                                <span>PNG, JPG, BMP, TIFF</span>
                                            </div>
                                        )}
                                    </div>

                                    <div className="atlas-software-upload-actions">
                                        <button
                                            type="button"
                                            onClick={runAnalysis}
                                            className="atlas-button atlas-button-primary atlas-button-block"
                                            disabled={!preview || analyzing}
                                        >
                                            {analyzing ? 'Analyzing image' : 'Analyze image'}
                                        </button>

                                        {error ? <div className="atlas-error-banner">{error}</div> : null}

                                        {analyzing ? (
                                            <div className="atlas-progress-block">
                                                <div className="atlas-progress-track">
                                                    <motion.div
                                                        className="atlas-progress-fill"
                                                        animate={{ width: `${progress}%` }}
                                                        transition={{ duration: 0.1 }}
                                                    />
                                                </div>
                                                <div className="atlas-progress-meta">
                                                    <span>{analysisSteps[stepIndex]}</span>
                                                    <strong>{Math.round(progress)}%</strong>
                                                </div>
                                            </div>
                                        ) : null}
                                    </div>
                                </div>

                                <div className="atlas-software-side">
                                    <article className="atlas-software-panel atlas-software-read-panel">
                                        <div className="atlas-software-panel-top">
                                            <span className="atlas-chip">What the model checks</span>
                                            <small>4 evidence streams</small>
                                        </div>

                                            <div className="atlas-software-read-layout">
                                                <div className="atlas-software-read-copy">
                                                <h3>One image goes in. Four evidence checks begin.</h3>
                                                <p>
                                                    The model compares scene meaning, sensor noise, repeated structure,
                                                    and localization signals before it makes a decision.
                                                </p>
                                            </div>

                                            <div className="atlas-software-process-list">
                                                {readStreams.map((stream) => (
                                                    <div key={stream.code} className="atlas-software-process">
                                                        <span>{stream.code}</span>
                                                        <strong>{stream.title}</strong>
                                                        <small>{stream.detail}</small>
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                    </article>

                                    <article className="atlas-software-panel atlas-software-return-panel">
                                        <div className="atlas-software-panel-top">
                                            <span className="atlas-chip">What you receive</span>
                                            <small>Review output</small>
                                        </div>

                                        <div className="atlas-software-return-grid">
                                            {returnStreams.map((stream) => (
                                                <div key={stream.label} className="atlas-software-return-card">
                                                    <strong>{stream.label}</strong>
                                                    <span>{stream.value}</span>
                                                    <small>{stream.detail}</small>
                                                </div>
                                            ))}
                                        </div>
                                    </article>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            ) : (
                <>
                    <div className="atlas-section-head atlas-software-heading atlas-software-reveal">
                        <span>Software workflow</span>
                        <h2>Upload an image. Get a verdict you can inspect.</h2>
                        <p>
                            The model decides whether the image is Authentic, Copy-Move, or Spliced,
                            then shows the evidence behind that result.
                        </p>
                    </div>

                    <div className="atlas-software-frame">
                        <div className="atlas-software-result-grid">
                            <article className="atlas-software-panel atlas-software-viewer atlas-software-reveal">
                                <div className="atlas-software-panel-top">
                                    <span className="atlas-chip">Evidence viewer</span>
                                    <small>{VIEW_INFO[viewMode].desc}</small>
                                </div>

                                <div className="atlas-viewer-stage">
                                    <AnimatePresence mode="wait">
                                        <motion.div
                                            key={viewMode}
                                            initial={{ opacity: 0 }}
                                            animate={{ opacity: 1 }}
                                            exit={{ opacity: 0 }}
                                            transition={{ duration: 0.22 }}
                                            className="atlas-viewer-image"
                                        >
                                            {displayImage ? (
                                                <img src={displayImage} alt={VIEW_INFO[viewMode].label} />
                                            ) : (
                                                <span>View not available</span>
                                            )}
                                        </motion.div>
                                    </AnimatePresence>
                                </div>

                                <div className="atlas-viewer-tabs">
                                    {(['original', 'gradcam', 'mask'] as const).map((mode) => {
                                        const disabled = (mode === 'gradcam' && !result.gradcam_base64)
                                            || (mode === 'mask' && !result.mask_base64)
                                        const active = viewMode === mode

                                        return (
                                            <button
                                                key={mode}
                                                type="button"
                                                className={`atlas-viewer-tab ${active ? 'is-active' : ''}`.trim()}
                                                onClick={() => !disabled && setViewMode(mode)}
                                                disabled={disabled}
                                            >
                                                {VIEW_INFO[mode].label}
                                            </button>
                                        )
                                    })}
                                </div>
                            </article>

                            <div className="atlas-software-dossier">
                                <article className={`atlas-software-panel atlas-verdict-panel atlas-software-reveal ${predictionTone(result.prediction)}`.trim()}>
                                    <div className="atlas-software-panel-top">
                                        <span className="atlas-chip">Result</span>
                                        <button type="button" className="atlas-soft-button" onClick={resetAnalysis}>
                                            Analyze another
                                        </button>
                                    </div>

                                    <div className="atlas-verdict-main">
                                        <strong>{formatPrediction(result.prediction)}</strong>
                                        <span>{(result.confidence * 100).toFixed(1)}%</span>
                                    </div>

                                    <div className="atlas-verdict-meta">
                                        <span className={`atlas-confidence-tier ${confidenceTierInfo(result.confidence_tier).className}`}>
                                            {confidenceTierInfo(result.confidence_tier).icon}{' '}
                                            {confidenceTierInfo(result.confidence_tier).label} confidence
                                        </span>
                                        {result.prediction !== 'Authentic' && (
                                            <span className="atlas-attribution-chip">
                                                EigenCAM + HiResCAM
                                            </span>
                                        )}
                                    </div>

                                    <p>{result.summary || result.explanation}</p>
                                </article>

                                <article className="atlas-software-panel atlas-software-reveal">
                                    <span className="atlas-chip">Class confidence</span>
                                    <div className="atlas-probability-stack">
                                        {probabilityRows.map((row) => (
                                            <div key={row.label} className="atlas-probability-row">
                                                <div className="atlas-probability-top">
                                                    <span>{row.label}</span>
                                                    <strong>{(row.value * 100).toFixed(1)}%</strong>
                                                </div>
                                                <div className="atlas-probability-track">
                                                    <div className="atlas-probability-fill" style={{ width: `${row.value * 100}%` }} />
                                                </div>
                                            </div>
                                        ))}
                                    </div>
                                </article>

                                <article className="atlas-software-panel atlas-software-reveal">
                                    <span className="atlas-chip">Run details</span>
                                    <div className="atlas-metadata-grid">
                                        <div>
                                            <strong>Model version</strong>
                                            <span>{result.model_version}</span>
                                        </div>
                                        <div>
                                            <strong>Processing time</strong>
                                            <span>{result.inference_time_ms} ms</span>
                                        </div>
                                        <div>
                                            <strong>Resolution</strong>
                                            <span>{result.input_resolution[0]} x {result.input_resolution[1]}</span>
                                        </div>
                                        <div>
                                            <strong>Confidence band</strong>
                                            <span className={`atlas-tier-badge ${confidenceTierInfo(result.confidence_tier).className}`}>
                                                {confidenceTierInfo(result.confidence_tier).icon}{' '}
                                                {result.confidence_tier}
                                            </span>
                                        </div>
                                        <div>
                                            <strong>Attribution engine</strong>
                                            <span>Multi-method ensemble</span>
                                        </div>
                                        <div>
                                            <strong>Calibrated</strong>
                                            <span>{result.calibrated ? 'Yes (isotonic)' : 'No (raw sigmoid)'}</span>
                                        </div>
                                    </div>

                                    {result.evidence && (
                                        <div className="atlas-evidence-detail">
                                            <strong className="atlas-evidence-heading">Evidence breakdown</strong>
                                            <div className="atlas-evidence-bars">
                                                <div className="atlas-evidence-row">
                                                    <span>Copy-Move signal</span>
                                                    <div className="atlas-evidence-track">
                                                        <div
                                                            className="atlas-evidence-fill atlas-fill-cm"
                                                            style={{ width: `${(result.evidence.cm_probability ?? 0) * 100}%` }}
                                                        />
                                                        {result.evidence.cm_threshold != null && (
                                                            <div
                                                                className="atlas-evidence-threshold"
                                                                style={{ left: `${result.evidence.cm_threshold * 100}%` }}
                                                                title={`Threshold: ${(result.evidence.cm_threshold * 100).toFixed(0)}%`}
                                                            />
                                                        )}
                                                    </div>
                                                    <strong>{((result.evidence.cm_probability ?? 0) * 100).toFixed(1)}%</strong>
                                                </div>
                                                <div className="atlas-evidence-row">
                                                    <span>Splicing signal</span>
                                                    <div className="atlas-evidence-track">
                                                        <div
                                                            className="atlas-evidence-fill atlas-fill-sp"
                                                            style={{ width: `${(result.evidence.sp_probability ?? 0) * 100}%` }}
                                                        />
                                                        {result.evidence.sp_threshold != null && (
                                                            <div
                                                                className="atlas-evidence-threshold"
                                                                style={{ left: `${result.evidence.sp_threshold * 100}%` }}
                                                                title={`Threshold: ${(result.evidence.sp_threshold * 100).toFixed(0)}%`}
                                                            />
                                                        )}
                                                    </div>
                                                    <strong>{((result.evidence.sp_probability ?? 0) * 100).toFixed(1)}%</strong>
                                                </div>
                                            </div>
                                        </div>
                                    )}

                                    <div className="atlas-case-note">
                                        <strong>File hash</strong>
                                        <span>{result.sha256}</span>
                                    </div>
                                    <p className="atlas-case-explanation">{result.explanation}</p>
                                </article>
                            </div>
                        </div>
                    </div>
                </>
            )}
        </section>
    )
}
