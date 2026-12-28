import React from 'react';
import { AmbientBackground } from './AmbientBackground';

export const CoverSlide: React.FC = () => {
  return (
    <div className="relative w-full h-full font-[var(--font-presentation)] text-white">
      <AmbientBackground color="blue" />
      
      <div className="relative z-10 w-full h-full flex flex-col justify-between px-[5.2%] pt-[4%] pb-[4%]">
        
        {/* Header */}
        <header className="flex justify-between items-center">
          {/* Logo SVG (129x40) */}
          <div className="w-[129px] h-[40px] flex items-center">
             <svg viewBox="0 0 129 40" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-full h-full text-white">
               <path d="M20 10 L30 30 L10 30 Z" fill="currentColor" />
               <text x="35" y="26" fill="currentColor" fontSize="20" fontWeight="bold" fontFamily="sans-serif">GRAPHO</text>
             </svg>
          </div>
          <div className="opacity-80 font-medium tracking-wide" style={{ fontSize: 'clamp(12px, 1.05vw, 20px)' }}>
            Pitch Deck
          </div>
        </header>

        {/* Center Content */}
        <main className="flex-1 flex flex-col justify-center translate-y-[-3%]">
          <h1 className="font-bold leading-[1.05] tracking-[-0.02em]" style={{ fontSize: 'clamp(32px, 5vw, 96px)' }}>
            AI-Powered Data Analytics
          </h1>
          <h2 className="opacity-90 mt-[1.5%] font-medium" style={{ fontSize: 'clamp(20px, 3vw, 48px)' }}>
            Unlocking Business Potential
          </h2>
          <p className="opacity-75 mt-[2%] font-light tracking-wide" style={{ fontSize: 'clamp(14px, 1.2vw, 24px)' }}>
            By John Doe
          </p>
        </main>

        {/* Footer */}
        <footer className="text-center opacity-60 tracking-widest font-medium" style={{ fontSize: 'clamp(12px, 1.05vw, 20px)' }}>
          2024
        </footer>

      </div>
    </div>
  );
};
