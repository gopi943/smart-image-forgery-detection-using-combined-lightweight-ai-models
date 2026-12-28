import React from 'react';
import { AmbientBackground } from './AmbientBackground';

export const QuoteSlide: React.FC = () => {
  return (
    <div className="relative w-full h-full font-[var(--font-presentation)] text-white flex items-center justify-center p-[5.2%]">
      <AmbientBackground color="orange" />
      
      <div className="relative z-10 w-full max-w-[70%] flex flex-col gap-[12px] text-center">
        <div className="opacity-90 font-medium tracking-wide flex justify-center items-center gap-4" style={{ fontSize: 'clamp(14px, 1.2vw, 20px)' }}>
          <div className="w-8 h-[1px] bg-white/50" />
          Andrew Ng
          <div className="w-8 h-[1px] bg-white/50" />
        </div>
        
        <h2 className="font-bold leading-[1.15] tracking-[-0.02em]" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>
          "Artificial Intelligence is the new electricity."
        </h2>
      </div>
    </div>
  );
};
