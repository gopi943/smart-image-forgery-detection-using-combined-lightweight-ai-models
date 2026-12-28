import { Presentation } from './Presentation'
import { CoverSlide } from './CoverSlide'
import { IntroSlide } from './IntroSlide'
import { AnalyticsSlide } from './AnalyticsSlide'
import { QuoteSlide } from './QuoteSlide'
import { OutroSlide } from './OutroSlide'

interface PitchDeckExperienceProps {
    onClose: () => void
}

export default function PitchDeckExperience({ onClose }: PitchDeckExperienceProps) {
    return (
        <Presentation
            slides={[
                <CoverSlide key="1" />,
                <IntroSlide key="2" />,
                <AnalyticsSlide key="3" />,
                <QuoteSlide key="4" />,
                <OutroSlide key="5" />,
            ]}
            onClose={onClose}
        />
    )
}
