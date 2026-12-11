import type { Metadata } from "next";
import Nav from "@/components/Nav";
import "./globals.css";

export const metadata: Metadata = {
  title: "AlphaTerminal | Pre-Trade Research Cockpit",
  description: "Multi-angle market features, counterfactual pre-trade gate, analog Monte Carlo and research lab.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-blue-500/30">
        <Nav />
        {children}
      </body>
    </html>
  );
}
