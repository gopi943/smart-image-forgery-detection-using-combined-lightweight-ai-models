import React from 'react';
import { AmbientBackground } from './AmbientBackground';
import { Monitor, Brain, Briefcase, Lightbulb, Shield } from 'lucide-react';

export const AnalyticsSlide: React.FC = () => {
  return (
    <div className="relative w-full h-full font-[var(--font-presentation)] text-white">
      <AmbientBackground color="emerald" />
      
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
          <div>Page 002</div>
        </header>

        {/* Main Content */}
        <main className="flex-1 flex flex-col mt-[4%]">
          {/* Titles */}
          <div className="text-center mb-[4%]">
            <h2 className="opacity-90 font-medium tracking-wide mb-2" style={{ fontSize: 'clamp(14px, 1.2vw, 24px)' }}>
              Transforming Data into Intelligence with
            </h2>
            <h1 className="font-bold tracking-[-0.02em] leading-tight" style={{ fontSize: 'clamp(28px, 4.5vw, 64px)' }}>
              AI-Powered Analytics
            </h1>
          </div>

          {/* Cards Grid using Flex */}
          <div className="flex flex-col flex-1 pb-[6%] justify-end" style={{ gap: 'clamp(10px, 2vw, 25px)' }}>
            
            {/* Top Row: 3 cards */}
            <div className="flex w-full h-[45%]" style={{ gap: 'clamp(10px, 2.5vw, 27px)' }}>
              {[
                { Icon: Monitor, title: 'Advanced Capabilities', desc: 'Real-time processing, predictive analytics, and machine learning.' },
                { Icon: Brain, title: 'Smarter Decision-Making', desc: 'Helping businesses unlock insights and optimize efficiency.' },
                { Icon: Briefcase, title: 'Industry Leader', desc: 'Driving AI-driven data analytics innovation.' }
              ].map((card, i) => (
                <div key={i} className="glass-card flex-1 flex flex-col justify-end rounded-2xl" style={{ padding: 'clamp(20px, 3vw, 48px)' }}>
                  <card.Icon className="text-white mb-auto" style={{ width: 'clamp(32px, 3vw, 48px)', height: 'clamp(32px, 3vw, 48px)' }} strokeWidth={1.5} />
                  <h3 className="font-bold tracking-tight mb-2 mt-4" style={{ fontSize: 'clamp(18px, 2vw, 36px)', lineHeight: 1.1 }}>
                    {card.title}
                  </h3>
                  <p className="opacity-80 font-light leading-[1.5]" style={{ fontSize: 'clamp(12px, 1.1vw, 20px)' }}>
                    {card.desc}
                  </p>
                </div>
              ))}
            </div>

            {/* Bottom Row: 2 cards */}
            <div className="flex w-full h-[45%]" style={{ gap: 'clamp(10px, 2.5vw, 25px)' }}>
              {[
                { Icon: Lightbulb, title: 'Future-Ready Solutions', desc: 'Empowering organizations to stay competitive in a data-driven world.' },
                { Icon: Shield, title: 'Scalable & Secure', desc: 'Ensuring seamless AI integration with robust data protection.' }
              ].map((card, i) => (
                <div key={i} className="glass-card flex-1 flex flex-col justify-end rounded-2xl" style={{ padding: 'clamp(20px, 3vw, 48px)' }}>
                  <card.Icon className="text-white mb-auto" style={{ width: 'clamp(32px, 3vw, 48px)', height: 'clamp(32px, 3vw, 48px)' }} strokeWidth={1.5} />
                  <h3 className="font-bold tracking-tight mb-2 mt-4" style={{ fontSize: 'clamp(18px, 2vw, 36px)', lineHeight: 1.1 }}>
                    {card.title}
                  </h3>
                  <p className="opacity-80 font-light leading-[1.5]" style={{ fontSize: 'clamp(12px, 1.1vw, 20px)' }}>
                    {card.desc}
                  </p>
                </div>
              ))}
            </div>

          </div>
        </main>
      </div>
    </div>
  );
};
