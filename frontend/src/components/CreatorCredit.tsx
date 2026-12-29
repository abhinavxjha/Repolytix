import { ArrowUpRight, Globe } from "lucide-react";

export function GithubMark({ size }: { size: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
      <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38v-1.49c-2.23.48-2.7-.95-2.7-.95-.36-.92-.89-1.17-.89-1.17-.73-.5.06-.49.06-.49.8.06 1.22.82 1.22.82.72 1.22 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.65-.89-3.65-3.96 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.22 2.2.82A7.7 7.7 0 018 3.84c.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.28.82 2.15 0 3.08-1.87 3.75-3.66 3.95.29.25.54.74.54 1.5v2.2c0 .21.15.46.55.38A8 8 0 008 0Z" />
    </svg>
  );
}

export function CreatorCredit() {
  return (
    <div className="creator-credit no-print">
      <span>
        Created by <strong>Abhinav Jha</strong>
      </span>
      <a
        href="https://github.com/abhinavxjha"
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Abhinav Jha on GitHub"
        title="GitHub"
      >
        <GithubMark size={16} />
        <span>GitHub</span>
      </a>
      <a
        href="https://portfolio-opal-ten-xcqejvpeq4.vercel.app/"
        target="_blank"
        rel="noopener noreferrer"
        aria-label="Abhinav Jha’s portfolio"
        title="Portfolio"
      >
        <Globe size={16} />
        <span>Portfolio</span>
        <ArrowUpRight size={15} />
      </a>
    </div>
  );
}
