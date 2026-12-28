import React from 'react';

interface AmbientBackgroundProps {
  color?: 'blue' | 'purple' | 'emerald' | 'orange' | 'fuchsia';
}

export const AmbientBackground: React.FC<AmbientBackgroundProps> = ({ color = 'blue' }) => {
  const getGradientText = () => {
    switch (color) {
      case 'blue':
        return 'radial-gradient(circle at 20% 30%, rgba(56, 189, 248, 0.15) 0%, transparent 50%), radial-gradient(circle at 80% 70%, rgba(59, 130, 246, 0.1) 0%, transparent 50%)';
      case 'purple':
        return 'radial-gradient(circle at 80% 20%, rgba(168, 85, 247, 0.15) 0%, transparent 50%), radial-gradient(circle at 20% 80%, rgba(147, 51, 234, 0.1) 0%, transparent 50%)';
      case 'emerald':
        return 'radial-gradient(circle at 50% 50%, rgba(52, 211, 153, 0.12) 0%, transparent 60%)';
      case 'orange':
        return 'radial-gradient(circle at 20% 80%, rgba(251, 146, 60, 0.12) 0%, transparent 50%), radial-gradient(circle at 80% 20%, rgba(249, 115, 22, 0.1) 0%, transparent 50%)';
      case 'fuchsia':
        return 'radial-gradient(circle at 50% 20%, rgba(217, 70, 239, 0.15) 0%, transparent 50%), radial-gradient(circle at 50% 80%, rgba(192, 38, 211, 0.1) 0%, transparent 50%)';
      default:
        return '';
    }
  };

  return (
    <div className="absolute inset-0 w-full h-full overflow-hidden bg-black pointer-events-none">
      {/* Dynamic colored glow */}
      <div
        className="absolute inset-0 w-full h-full transition-all duration-1000"
        style={{ background: getGradientText() }}
      />
      
      {/* Grid overlay for texture */}
      <div 
        className="absolute inset-0 w-full h-full opacity-20"
        style={{
          backgroundImage: 'linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px)',
          backgroundSize: '40px 40px',
          maskImage: 'radial-gradient(ellipse at center, black 40%, transparent 80%)',
          WebkitMaskImage: 'radial-gradient(ellipse at center, black 40%, transparent 80%)'
        }}
      />

      {/* scanline */}
      <div className="absolute inset-0 w-full h-full opacity-[0.03] pointer-events-none bg-[repeating-linear-gradient(0deg,transparent,transparent_1px,#fff_1px,#fff_2px)]" />
    </div>
  );
};
