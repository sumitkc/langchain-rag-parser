/**
 * Parse the assistant's Markdown answer into structure the UI can style.
 *
 * Expected shape (see backend/app/rag/answer.py):
 *
 *   ### Summary
 *   text...
 *   ### By episode
 *   - **Episode title**: key points (00:01:10 - 00:03:20) [1][2]
 *   ### Common themes and differences
 *   text...
 *
 *   **Sources**
 *   - [1] Episode title (00:01:10 - 00:03:20)
 *
 * Anything that does not match falls back to plain paragraphs, so odd answers and error
 * messages still render, and a half-streamed answer parses as far as it has got.
 */

export interface EpisodeItem {
  title: string | null;
  range: string | null; // "00:00:40 – 00:06:35"
  body: string;
}

export interface Section {
  heading: string | null;
  kind: "episodes" | "text";
  paragraphs: string[]; // for "text"
  episodes: EpisodeItem[]; // for "episodes"
}

export interface Source {
  n: number;
  title: string;
  range: string;
}

export interface ParsedAnswer {
  sections: Section[];
  sources: Source[];
}

const SOURCES_MARKER = "**Sources**";
const TS = String.raw`\d{1,2}:\d{2}:\d{2}`;
const TS_GROUP_RE = new RegExp(String.raw`\(\s*(${TS})(?:\s*[-–—]\s*(${TS}))?\s*\)`, "g");
const SOURCE_LINE_RE = new RegExp(String.raw`^-\s*\[(\d+)\]\s*(.+?)\s*\(\s*(${TS})\s*[-–—]\s*(${TS})\s*\)\s*$`);

function toSeconds(ts: string): number {
  const [h, m, s] = ts.split(":").map(Number);
  return h * 3600 + m * 60 + s;
}

function formatRange(start: string, end: string): string {
  return start === end ? start : `${start} – ${end}`;
}

/** Pull "(00:00:40 - 00:01:05)" groups out of text; returns the text without them and one combined range. */
export function extractRange(text: string): { text: string; range: string | null } {
  const stamps: string[] = [];
  const stripped = text.replace(TS_GROUP_RE, (_m, a: string, b?: string) => {
    stamps.push(a);
    if (b) stamps.push(b);
    return "";
  });
  if (stamps.length === 0) return { text, range: null };
  const sorted = [...stamps].sort((x, y) => toSeconds(x) - toSeconds(y));
  const cleaned = stripped
    .replace(/\s+([.,;:])/g, "$1")
    .replace(/[ \t]{2,}/g, " ")
    .trim();
  return { text: cleaned, range: formatRange(sorted[0], sorted[sorted.length - 1]) };
}

function parseEpisode(raw: string): EpisodeItem {
  const flat = raw.replace(/\s*\n\s*/g, " ").trim();
  const m = flat.match(/^\*\*(.+?)\*\*\s*:?\s*(.*)$/);
  const title = m ? m[1].trim() : null;
  const { text, range } = extractRange(m ? m[2] : flat);
  return { title, range, body: text };
}

function parseEpisodes(body: string): EpisodeItem[] {
  const items: string[] = [];
  for (const line of body.split("\n")) {
    if (/^\s*[-*]\s+/.test(line)) items.push(line.replace(/^\s*[-*]\s+/, ""));
    else if (line.trim() && items.length) items[items.length - 1] += " " + line.trim();
  }
  return items.map(parseEpisode);
}

function parseSources(text: string): Source[] {
  const out: Source[] = [];
  for (const line of text.split("\n")) {
    const m = line.trim().match(SOURCE_LINE_RE);
    if (m) out.push({ n: Number(m[1]), title: m[2], range: formatRange(m[3], m[4]) });
  }
  return out;
}

export function parseAnswer(content: string): ParsedAnswer {
  const cut = content.lastIndexOf(SOURCES_MARKER);
  let main = cut === -1 ? content : content.slice(0, cut);
  // drop a "Sources" list the model wrote itself, so only the app-generated one is shown
  const own = main.search(/^[ \t]*(?:#{1,6}[ \t]+)?[*_]*(?:Sources|References)[*_]*[ \t]*:?[ \t]*[*_]*[ \t]*$/im);
  if (own !== -1) main = main.slice(0, own);
  const sources = cut === -1 ? [] : parseSources(content.slice(cut + SOURCES_MARKER.length));

  const sections: Section[] = [];
  const parts = main.split(/^#{1,4}\s+(.+?)\s*$/m); // [pre, heading1, body1, heading2, body2, ...]
  const push = (heading: string | null, body: string) => {
    const trimmed = body.trim();
    if (!heading && !trimmed) return;
    const isEpisodes = heading !== null && /episode/i.test(heading) && /^\s*[-*]\s+/m.test(trimmed);
    sections.push({
      heading,
      kind: isEpisodes ? "episodes" : "text",
      paragraphs: isEpisodes ? [] : trimmed.split(/\n{2,}/).map((p) => p.trim()).filter(Boolean),
      episodes: isEpisodes ? parseEpisodes(trimmed) : [],
    });
  };
  push(null, parts[0]);
  for (let i = 1; i < parts.length; i += 2) push(parts[i], parts[i + 1] ?? "");
  return { sections, sources };
}
