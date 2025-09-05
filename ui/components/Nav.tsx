"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/videos", label: "Відео" },
  { href: "/persons", label: "Персони" },
];

export default function Nav() {
  const pathname = usePathname();

  const isActive = (href: string) => {
    if (href === "/videos")
      return pathname === "/videos" || pathname?.startsWith("/videos/");
    if (href === "/persons")
      return pathname === "/persons" || pathname?.startsWith("/persons/");
    return pathname === href;
  };

  return (
    <header className="sticky top-0 z-40 border-b bg-white/80 backdrop-blur">
      <div className="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between">
        <Link href="/" className="font-semibold tracking-tight">
          Face&nbsp;PoC
        </Link>
        <nav className="flex items-center gap-1">
          {LINKS.map((link) => (
            <Link
              key={link.href}
              href={link.href}
              className={[
                "px-3 py-2 rounded-lg text-sm font-medium transition",
                isActive(link.href)
                  ? "bg-black text-white"
                  : "text-gray-700 hover:bg-gray-100",
              ].join(" ")}
            >
              {link.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
