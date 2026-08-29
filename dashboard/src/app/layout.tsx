import type { Metadata } from "next";
import { Poppins } from "next/font/google";
import "./globals.css";
import DashboardShell from "@/components/DashboardShell";

const poppins = Poppins({
  subsets: ["latin"],
  weight: ["300", "400", "500", "600", "700", "800"],
  variable: "--font-poppins",
  display: "swap",
});

export const metadata: Metadata = {
  title: "Predictive Maintenance — Rolling Bearing Decision Support",
  description: "Risk-aware predictive maintenance and remaining useful life decision support system for rolling element bearings.",
  icons: {
    icon: "/logo.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`light ${poppins.variable}`}>
      <body className="bg-[#f8fafc] text-slate-900 min-h-screen font-sans">
        <DashboardShell>{children}</DashboardShell>
      </body>
    </html>
  );
}
