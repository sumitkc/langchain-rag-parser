import type { ReactNode } from "react";
import { parseAnswer } from "@/lib/answer";

/** Render **bold** and [n] citation markers inside a line of text. */
function Inline({ text }: { text: string }) {
  const nodes: ReactNode[] = [];
  text.split(/(\*\*[^*]+\*\*|\[\d+\])/g).forEach((part, i) => {
    if (!part) return;
    const cite = part.match(/^\[(\d+)\]$/);
    if (cite) nodes.push(<span key={i} className="cite">{cite[1]}</span>);
    else if (part.startsWith("**") && part.endsWith("**")) nodes.push(<strong key={i}>{part.slice(2, -2)}</strong>);
    else nodes.push(part);
  });
  return <>{nodes}</>;
}

export default function Answer({ content }: { content: string }) {
  const { sections, sources } = parseAnswer(content);

  return (
    <div className="answer">
      {sections.map((s, i) => (
        <section key={i} className="answer-section">
          {s.heading && <h2 className="answer-label">{s.heading}</h2>}

          {s.kind === "text" &&
            s.paragraphs.map((p, j) => (
              <p key={j} className="answer-p">
                <Inline text={p} />
              </p>
            ))}

          {s.kind === "episodes" && (
            <ul className="episodes">
              {s.episodes.map((e, j) => (
                <li key={j} className="episode">
                  {(e.title || e.range) && (
                    <div className="episode-head">
                      {e.title && <strong className="episode-title">{e.title}</strong>}
                      {e.range && <span className="mono">{e.range}</span>}
                    </div>
                  )}
                  <p className="episode-body">
                    <Inline text={e.body} />
                  </p>
                </li>
              ))}
            </ul>
          )}
        </section>
      ))}

      {sources.length > 0 && (
        <section className="answer-section sources">
          <h2 className="answer-label">Sources</h2>
          <ul>
            {sources.map((s) => (
              <li key={s.n}>
                <span className="cite cite-flat">{s.n}</span>
                <span>{s.title}</span>
                <span className="mono">{s.range}</span>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
