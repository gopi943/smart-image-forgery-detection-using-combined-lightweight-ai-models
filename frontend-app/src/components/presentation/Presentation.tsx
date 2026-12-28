import React, { useState, useEffect, useCallback } from 'react';
import type { ReactNode } from 'react';
import { ChevronLeft, ChevronRight, Maximize } from 'lucide-react';

interface PresentationProps {
  slides: ReactNode[];
  onClose?: () => void;
}

export const Presentation: React.FC<PresentationProps> = ({ slides, onClose }) => {
  const [currentSlide, setCurrentSlide] = useState(0);
  const [showControls, setShowControls] = useState(true);
  const totalSlides = slides.length;

  const nextSlide = useCallback(() => {
    setCurrentSlide((prev) => Math.min(prev + 1, totalSlides - 1));
  }, [totalSlides]);

  const prevSlide = useCallback(() => {
    setCurrentSlide((prev) => Math.max(prev - 1, 0));
  }, []);

  const toggleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen().catch((err) => {
        console.error(`Error attempting to enable fullscreen: ${err.message}`);
      });
    } else {
      if (document.exitFullscreen) {
        document.exitFullscreen();
      }
    }
  }, []);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      switch (e.key) {
        case 'ArrowRight':
        case 'ArrowDown':
        case ' ':
          e.preventDefault();
          nextSlide();
          break;
        case 'ArrowLeft':
        case 'ArrowUp':
          e.preventDefault();
          prevSlide();
          break;
        case 'f':
        case 'F':
          e.preventDefault();
          toggleFullscreen();
          break;
        case 'Escape':
          if (document.fullscreenElement) {
            document.exitFullscreen();
          } else if (onClose) {
            onClose();
          }
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [nextSlide, prevSlide, toggleFullscreen, onClose]);

  useEffect(() => {
    let timeout: number;
    const handleMouseMove = () => {
      setShowControls(true);
      clearTimeout(timeout);
      timeout = setTimeout(() => setShowControls(false), 3000);
    };

    window.addEventListener('mousemove', handleMouseMove);
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      clearTimeout(timeout);
    };
  }, []);

  return (
    <div className="fixed inset-0 w-full h-full bg-black text-white overflow-hidden font-[var(--font-presentation)] z-[99999]">
      {/* Slides rendered via a stack for smooth transitions */}
      {slides.map((slide, idx) => {
        const isActive = idx === currentSlide;
        const isPast = idx < currentSlide;
        const isFuture = idx > currentSlide;

        let transform = 'scale(1)';
        let opacity = 1;

        if (isPast) {
          transform = 'scale(0.95)';
          opacity = 0;
        } else if (isFuture) {
          transform = 'scale(1.05)';
          opacity = 0;
        }

        return (
          <div
            key={idx}
            className="absolute inset-0 w-full h-full transition-all duration-500 ease-in-out pointer-events-none"
            style={{
              opacity,
              transform,
              zIndex: isActive ? 10 : 0,
            }}
          >
            <div className={`w-full h-full ${isActive ? 'pointer-events-auto' : ''}`}>
              {slide}
            </div>
          </div>
        );
      })}

      {/* Auto-hiding controls overlay */}
      <div
        className={`fixed inset-0 pointer-events-none z-50 transition-opacity duration-300 ${
          showControls ? 'opacity-100' : 'opacity-0'
        }`}
      >
        {/* Top-right hint */}
        <div className="absolute top-[4%] right-[5.2%] text-[11px] text-white/40 tracking-wider">
          ← → Navigate &middot; F Fullscreen {onClose && '&middot; ESC Close'}
        </div>

        {/* Bottom Navigation Bar */}
        <div className="absolute bottom-[4%] left-[5.2%] right-[5.2%] flex justify-between items-center pointer-events-auto">
          {/* Left: Slide counter */}
          <div className="text-white/50 text-[13px] tabular-nums font-medium tracking-wide">
            {currentSlide + 1} / {totalSlides}
          </div>

          {/* Center: Progress dots */}
          <div className="flex gap-2 items-center">
            {slides.map((_, idx) => (
              <div
                key={idx}
                className={`h-[6px] rounded-full transition-all duration-300 ${
                  idx === currentSlide
                    ? 'w-[24px] bg-white/90'
                    : 'w-[6px] bg-white/30 cursor-pointer hover:bg-white/50'
                }`}
                onClick={() => setCurrentSlide(idx)}
              />
            ))}
          </div>

          {/* Right: Controls */}
          <div className="flex items-center gap-1">
            <button
              onClick={prevSlide}
              disabled={currentSlide === 0}
              className="p-2 text-white/50 hover:text-white/90 hover:bg-white/10 rounded-full transition-colors disabled:opacity-30 disabled:hover:bg-transparent"
            >
              <ChevronLeft size={20} />
            </button>
            <button
              onClick={nextSlide}
              disabled={currentSlide === totalSlides - 1}
              className="p-2 text-white/50 hover:text-white/90 hover:bg-white/10 rounded-full transition-colors disabled:opacity-30 disabled:hover:bg-transparent"
            >
              <ChevronRight size={20} />
            </button>
            <div className="w-[1px] h-4 bg-white/20 mx-2" />
            <button
              onClick={toggleFullscreen}
              className="p-2 text-white/50 hover:text-white/90 hover:bg-white/10 rounded-full transition-colors"
            >
              <Maximize size={18} />
            </button>
            {onClose && (
              <button
                onClick={onClose}
                className="p-2 text-white/50 hover:text-white/90 hover:bg-white/10 rounded-full transition-colors ml-1 text-xs"
              >
                Close
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
