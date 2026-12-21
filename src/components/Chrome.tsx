import type { ReactNode } from "react";
import { site } from "../site.js";
import { Logo } from "./Logo.js";

export function Navbar({ label }: { label: string }) {
    return (
        <header className="navbar">
            <div className="navbar-inner">
                <div className="brand">
                    <span className="mark" aria-hidden="true"><Logo size={28} /></span>
                    <span className="wordmark">TenGear Chat</span>
                    <span className="pill">{label}</span>
                </div>
                <nav className="nav-links" aria-label="Profile">
                    <a href={site.linkedin} target="_blank" rel="noreferrer">LinkedIn</a>
                    <a href={site.github} target="_blank" rel="noreferrer">GitHub</a>
                    <a href={site.x} target="_blank" rel="noreferrer">X</a>
                </nav>
            </div>
            <p className="params-line">{label}</p>
        </header>
    );
}

export function Footer() {
    const year = new Date().getFullYear();
    return (
        <footer className="footer">
            <span>© {year} {site.name}</span>
            <a className="powered" href={site.tengear} target="_blank" rel="noreferrer">
                Powered by <Logo size={14} /> <strong>TenGear</strong>
            </a>
            <a href={site.orgGithub + "/core"} target="_blank" rel="noreferrer">TenGear GitHub</a>
        </footer>
    );
}

export function Card({ className, children }: { className?: string; children: ReactNode }) {
    return <section className={className ? `card ${className}` : "card"}>{children}</section>;
}
