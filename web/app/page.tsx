import Hero from "@/components/Hero/Hero";
import Marquee from "@/components/Marquee/Marquee";
import HowItWorks from "@/components/HowItWorks/HowItWorks";
import FeatureA from "@/components/FeatureA/FeatureA";
import FeatureB from "@/components/FeatureB/FeatureB";
import CTASection from "@/components/CTASection/CTASection";
import WorldsFairFooter from "@/components/WorldsFairFooter/WorldsFairFooter";

export default function Home() {
  return (
    <main>
      <Hero />
      <Marquee />
      <HowItWorks />
      <FeatureA />
      <FeatureB />
      <CTASection />
      <WorldsFairFooter />
    </main>
  );
}
