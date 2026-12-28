import React from 'react';
import { AmbientBackground } from './AmbientBackground';

export const IntroSlide: React.FC = () => {
  return (
    <div className="relative w-full h-full font-[var(--font-presentation)] text-white">
      <AmbientBackground color="purple" />
      
      <div className="relative z-10 w-full h-full flex flex-col px-[5.2%] pt-[4%] pb-[4%]">
        
        {/* Header */}
        <header className="flex justify-between items-center opacity-80 font-medium" style={{ fontSize: 'clamp(12px, 1.05vw, 20px)' }}>
          <div className="w-[129px] h-[40px] flex items-center">
             <svg viewBox="0 0 129 40" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-full h-full text-white">
               <path d="M20 10 L30 30 L10 30 Z" fill="currentColor" />
               <text x="35" y="26" fill="currentColor" fontSize="20" fontWeight="bold" fontFamily="sans-serif">GRAPHO</text>
             </svg>
          </div>
          <div>Pitch Deck</div>
          <div>Page 001</div>
        </header>

        {/* Main Content */}
        <main className="flex-1 flex flex-col justify-center">
          <h1 className="font-bold leading-[1.05] tracking-[-0.02em]" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>
            The Rise of AI<br />in Data Analytics
          </h1>
          
          {/* Three-column layout */}
          <div className="flex flex-row justify-between items-end mt-[3.5%] gap-[4%] w-full">
            
            {/* Column 1 */}
            <div className="flex-[0_0_22%] flex flex-col">
              <p className="opacity-90 font-light leading-[1.5]" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>
                The AI in data analytics market is projected to grow from $150B to over $300B by the next decade.
              </p>
              <div className="flex items-baseline mt-4 gap-2">
                <span className="font-bold tracking-tight" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>$300</span>
                <span className="opacity-80 font-medium tracking-wide" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>B by 2027</span>
              </div>
            </div>

            {/* Column 2 */}
            <div className="flex-[0_0_38%]">
              <p className="opacity-90 font-light leading-[1.5]" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>
                Organizations adopting AI-driven analysis are experiencing unprecedented agility. By shifting from reactive reporting to predictive modeling, enterprises can anticipate market changes, streamline operations, and capture untapped revenue streams at a scale never seen before.
              </p>
            </div>

            {/* Column 3 */}
            <div className="flex-[0_0_20%] flex flex-col justify-end">
              <span className="font-bold tracking-tight" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>25-40%</span>
              <p className="opacity-90 font-light leading-[1.5] mt-2 mb-4" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>
                Increase in operational efficiency
              </p>
              
              {/* Mini SVG Graph */}
              <div className="w-full h-[60px] relative">
                <svg viewBox="0 0 100 40" className="w-full h-full overflow-visible preserveAspectRatio-none" preserveAspectRatio="none">
                  {/* Gradient Area */}
                  <defs>
                    <linearGradient id="lineGrad" x1="0" x2="0" y1="0" y2="1">
                      <stop offset="0%" stopColor="#D2FF55" stopOpacity="0.4" />
                      <stop offset="100%" stopColor="#D2FF55" stopOpacity="0" />
                    </linearGradient>
                  </defs>
                  <path d="M0 40 L0 30 Q 25 10, 50 25 T 100 5 L100 40 Z" fill="url(#lineGrad)" />
                  {/* Line */}
                  <path d="M0 30 Q 25 10, 50 25 T 100 5" fill="none" stroke="white" strokeWidth="2" strokeLinecap="round" />
                  {/* Dots */}
                  <circle cx="0" cy="30" r="3" fill="#B750B2" stroke="white" strokeWidth="1.5" />
                  <circle cx="100" cy="5" r="3" fill="#B750B2" stroke="white" strokeWidth="1.5" />
                </svg>
              </div>
            </div>

          </div>
        </main>

        {/* Footer */}
        <footer className="text-right opacity-60 font-medium" style={{ fontSize: 'clamp(12px, 1.05vw, 20px)' }}>
          The Rise of AI
        </footer>

      </div>
    </div>
  );
};
