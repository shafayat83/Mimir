import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Mimir — Autonomous Intelligent Agent",
  description: "A powerful full-stack AI system created solo by Shafayat.",
  icons: {
    icon: "/icon.svg",
    shortcut: "/icon.svg",
    apple: "/icon.svg",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="bg-mimir-dark text-mimir-text min-h-screen flex flex-col">
        {children}
      </body>
    </html>
  );
}

