import type { Metadata } from "next";
import { IBM_Plex_Sans, IBM_Plex_Mono, IM_Fell_English, Old_Standard_TT, Libre_Baskerville, Inter } from "next/font/google";
import GlyphMap from "@/components/Access/GlyphMap";
import "@/styles/globals.css";
import styles from "./layout.module.css";

const ibmPlexSans = IBM_Plex_Sans({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600"],
  variable: "--font-sans",
  display: "swap",
});

const ibmPlexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["300", "400", "500"],
  variable: "--font-mono",
  display: "swap",
});

const imFellEnglish = IM_Fell_English({
  subsets: ["latin"],
  weight: "400",
  style: ["normal", "italic"],
  variable: "--font-serif",
  display: "swap",
});

const inter = Inter({
  subsets: ["latin"],
  weight: ["300", "400"],
  variable: "--font-inter",
  display: "swap",
});

const oldStandardTT = Old_Standard_TT({
  subsets: ["latin"],
  weight: ["400", "700"],
  style: ["normal", "italic"],
  variable: "--font-old-standard",
  display: "swap",
});

const libreBaskerville = Libre_Baskerville({
  subsets: ["latin"],
  weight: "700",
  variable: "--font-libre-baskerville",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Humboldt — Discover Connections Across Science",
  description:
    "A cross-domain research discovery tool that finds unexpected connections between natural science, engineering, and ecology.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${ibmPlexSans.variable} ${ibmPlexMono.variable} ${imFellEnglish.variable} ${oldStandardTT.variable} ${libreBaskerville.variable} ${inter.variable}`}
    >
      <body>
        <div className={styles.mapBackground} aria-hidden="true"><GlyphMap /></div>
        <div className={styles.siteContent}>{children}</div>
      </body>
    </html>
  );
}
