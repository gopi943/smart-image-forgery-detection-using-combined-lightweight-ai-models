import { Suspense, lazy, startTransition, useEffect, useRef, useState } from 'react'
import LoadingScreen from './components/LoadingScreen'
import Hero from './components/Hero'

import './index.css'
import { Play } from 'lucide-react'

const ImageAnalyzer = lazy(() => import('./components/ImageAnalyzer'))
const ModelPerformance = lazy(() => import('./components/ModelPerformance'))
const ResearchHighlights = lazy(() => import('./components/ResearchHighlights'))
const ContactFooter = lazy(() => import('./components/ContactFooter'))
const PitchDeckExperience = lazy(() => import('./components/presentation/PitchDeckExperience'))

type LaunchPhase = 'loading' | 'transitioning' | 'ready'

export default function App() {
  const [launchPhase, setLaunchPhase] = useState<LaunchPhase>('loading')
  const [showSections, setShowSections] = useState(false)
  const [showPitchDeck, setShowPitchDeck] = useState(false)
  const settleFrameRef = useRef<number | null>(null)
  const readyFrameRef = useRef<number | null>(null)
  const sectionsTimerRef = useRef<number | null>(null)

  const clearLaunchWork = () => {
    if (settleFrameRef.current !== null) {
      window.cancelAnimationFrame(settleFrameRef.current)
      settleFrameRef.current = null
    }

    if (readyFrameRef.current !== null) {
      window.cancelAnimationFrame(readyFrameRef.current)
      readyFrameRef.current = null
    }

    if (sectionsTimerRef.current !== null) {
      window.clearTimeout(sectionsTimerRef.current)
      sectionsTimerRef.current = null
    }
  }

  useEffect(() => clearLaunchWork, [])

  const handleLoadingComplete = () => {
    clearLaunchWork()
    setLaunchPhase('transitioning')

    settleFrameRef.current = window.requestAnimationFrame(() => {
      readyFrameRef.current = window.requestAnimationFrame(() => {
        setLaunchPhase('ready')
        sectionsTimerRef.current = window.setTimeout(() => {
          startTransition(() => setShowSections(true))
        }, 180)
      })
    })
  }

  if (showPitchDeck) {
    return (
      <Suspense fallback={<div className="atlas-deck-loader">Opening pitch deck...</div>}>
        <PitchDeckExperience onClose={() => setShowPitchDeck(false)} />
      </Suspense>
    )
  }

  return (
    <>
      {launchPhase === 'loading' && <LoadingScreen onComplete={handleLoadingComplete} />}
      <Hero phase={launchPhase} />
      {showSections && (
        <Suspense fallback={null}>
          <div className="atlas-content-shell">
            <ImageAnalyzer />
            <ModelPerformance />
            <ResearchHighlights />
            <ContactFooter />
          </div>
        </Suspense>
      )}
      
      {/* Floating Action Button to launch the Pitch Deck */}
      {showSections && (
        <button 
          onClick={() => startTransition(() => setShowPitchDeck(true))}
          className="atlas-pitchdeck-button"
        >
          <Play size={18} fill="currentColor" />
          <span className="font-semibold tracking-wide text-sm">Open AI Pitch Deck</span>
        </button>
      )}
    </>
  )
}
