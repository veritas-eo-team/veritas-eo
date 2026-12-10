import type { Metadata } from "next";
import type { ReactNode } from "react";

import Footer from "@/components/Footer";
import Nav from "@/components/Nav";

import "./globals.css";

export const metadata: Metadata = {
  title: "VERITAS · Weather data trust monitor",
  description:
    "Checks a daily solar-radiation series against NASA POWER neighbours, clear-sky physics and Sentinel-2 cloud to give one trust score per day, with the reasons behind it.",
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">
        <Nav />
        <main>{children}</main>
        <Footer />
      </body>
    </html>
  );
}
