import React from 'react';
import { AmbientBackground } from './AmbientBackground';
import { Phone, Mail, MapPin } from 'lucide-react';

export const OutroSlide: React.FC = () => {
  return (
    <div className="relative w-full h-full font-[var(--font-presentation)] text-white">
      <AmbientBackground color="blue" />
      
      <div className="relative z-10 w-full h-full flex flex-col justify-between px-[5.2%] pt-[4%] pb-[4%]">
        
        {/* Header */}
        <header className="flex justify-between items-center opacity-80 font-medium" style={{ fontSize: 'clamp(12px, 1.05vw, 20px)' }}>
          <div className="w-[129px] h-[40px] flex items-center">
             <svg viewBox="0 0 129 40" fill="none" xmlns="http://www.w3.org/2000/svg" className="w-full h-full text-white">
               <path d="M20 10 L30 30 L10 30 Z" fill="currentColor" />
               <text x="35" y="26" fill="currentColor" fontSize="20" fontWeight="bold" fontFamily="sans-serif">GRAPHO</text>
             </svg>
          </div>
          <div>Pitch Deck</div>
          <div>Page 020</div>
        </header>

        {/* Main Content */}
        <main className="flex-1 flex flex-col justify-center">
          <h1 className="font-bold leading-[1.05] tracking-[-0.02em]" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>
            Contact Information &<br />Final Call to Action
          </h1>
          
          <p className="opacity-90 font-light leading-[1.5] max-w-[38%] mt-[3%]" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>
            Empower your business with state-of-the-art AI solutions. Partner with us to navigate the data-driven future.
          </p>

          <div className="flex flex-col mt-[3%]" style={{ gap: 'clamp(12px, 1.5vw, 19px)' }}>
            
            <a href="http://Instagram.com/grapho" target="_blank" rel="noreferrer" className="flex items-center gap-4 hover:opacity-80 transition-opacity w-fit">
              <div className="flex items-center justify-center p-2 rounded-lg bg-white/10" style={{ width: 'clamp(32px, 3vw, 44px)', height: 'clamp(32px, 3vw, 44px)' }}>
                {/* Simple Instagram SVG */}
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" className="w-full h-full">
                  <rect x="2" y="2" width="20" height="20" rx="5" ry="5"></rect>
                  <path d="M16 11.37A4 4 0 1 1 12.63 8 4 4 0 0 1 16 11.37z"></path>
                  <line x1="17.5" y1="6.5" x2="17.51" y2="6.5"></line>
                </svg>
              </div>
              <span className="font-medium tracking-wide" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>Instagram.com/grapho</span>
            </a>

            <a href="http://Facebook.com/grapho" target="_blank" rel="noreferrer" className="flex items-center gap-4 hover:opacity-80 transition-opacity w-fit">
              <div className="flex items-center justify-center p-2 rounded-lg bg-white/10" style={{ width: 'clamp(32px, 3vw, 44px)', height: 'clamp(32px, 3vw, 44px)' }}>
                {/* Simple Facebook SVG */}
                <svg viewBox="0 0 24 24" fill="currentColor" className="w-full h-full">
                  <path d="M18 2h-3a5 5 0 0 0-5 5v3H7v4h3v8h4v-8h3l1-4h-4V7a1 1 0 0 1 1-1h3z"></path>
                </svg>
              </div>
              <span className="font-medium tracking-wide" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>Facebook.com/grapho</span>
            </a>

            <div className="flex items-center gap-4 w-fit">
              <div className="flex items-center justify-center p-2 rounded-lg bg-white/10" style={{ width: 'clamp(32px, 3vw, 44px)', height: 'clamp(32px, 3vw, 44px)' }}>
                <Phone strokeWidth={2} className="w-full h-full" />
              </div>
              <span className="font-medium tracking-wide" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>+1 (415) 987-6543</span>
            </div>

            <div className="flex items-center gap-4 w-fit">
              <div className="flex items-center justify-center p-2 rounded-lg bg-white/10" style={{ width: 'clamp(32px, 3vw, 44px)', height: 'clamp(32px, 3vw, 44px)' }}>
                <Mail strokeWidth={2} className="w-full h-full" />
              </div>
              <span className="font-medium tracking-wide" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>contact@optimalai.com</span>
            </div>

            <div className="flex items-center gap-4 w-fit">
              <div className="flex items-center justify-center p-2 rounded-lg bg-white/10" style={{ width: 'clamp(32px, 3vw, 44px)', height: 'clamp(32px, 3vw, 44px)' }}>
                <MapPin strokeWidth={2} className="w-full h-full" />
              </div>
              <span className="font-medium tracking-wide opacity-90" style={{ fontSize: 'clamp(13px, 1.1vw, 20px)' }}>Headquarters: San Francisco, CA, USA</span>
            </div>

          </div>
        </main>
      </div>
    </div>
  );
};
