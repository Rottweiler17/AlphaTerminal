import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AlphaTerminal | Institutional Pre-Trade & Quant Cockpit",
  description:
    "Multi-angle market intelligence, counterfactual trade scoring, Monte Carlo simulation, and execution cockpit.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen antialiased selection:bg-blue-500/30">{children}</body>
    </html>
  );
}
