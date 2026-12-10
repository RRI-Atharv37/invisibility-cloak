// Just enough Markdown for the policy pages. Everything becomes DOM text nodes, never innerHTML.

import { element } from "../ui/dom";

const INLINE = /\*\*(.+?)\*\*|\*(.+?)\*|`(.+?)`|\[(.+?)\]\((.+?)\)|(https:\/\/[^\s)]*[^\s).,])/g;

export function renderMarkdown(markdown: string, into: HTMLElement): void {
  const blocks = markdown.replaceAll("\r\n", "\n").split(/\n{2,}/);
  for (const block of blocks) {
    const lines = block.split("\n").filter((line) => line.trim() !== "");
    const first = lines[0];
    if (first === undefined) continue;
    const heading = /^(#{1,3}) (.*)$/.exec(first);
    if (heading) {
      const level = `h${String(heading[1]?.length ?? 1)}` as "h1" | "h2" | "h3";
      into.append(element(level, {}, ...inline(heading[2] ?? "")));
    } else if (first.startsWith("|")) {
      into.append(table(lines));
    } else if (/^(-|\d+\.) /.test(first)) {
      const items = lines.map((line) =>
        element("li", {}, ...inline(line.replace(/^(-|\d+\.) /, ""))),
      );
      into.append(element(first.startsWith("-") ? "ul" : "ol", {}, ...items));
    } else {
      into.append(element("p", {}, ...inline(lines.join(" "))));
    }
  }
}

function table(lines: string[]): HTMLElement {
  const cells = (line: string, tag: "th" | "td") =>
    element(
      "tr",
      {},
      ...line
        .split("|")
        .slice(1, -1)
        .map((cell) => element(tag, {}, ...inline(cell.trim()))),
    );
  const [header = "", , ...rows] = lines; // the second line only separates header from body
  return element(
    "table",
    {},
    element("thead", {}, cells(header, "th")),
    element("tbody", {}, ...rows.map((row) => cells(row, "td"))),
  );
}

function inline(text: string): (Node | string)[] {
  const out: (Node | string)[] = [];
  let end = 0;
  for (const match of text.matchAll(INLINE)) {
    const [whole, bold, italic, code, label, href, bare] = match;
    out.push(text.slice(end, match.index));
    if (bold !== undefined) out.push(element("strong", {}, ...inline(bold)));
    else if (italic !== undefined) out.push(element("em", {}, ...inline(italic)));
    else if (code !== undefined) out.push(element("code", {}, code));
    else if (label !== undefined && href !== undefined) out.push(anchor(href, label));
    else if (bare !== undefined) out.push(anchor(bare, bare));
    end = match.index + whole.length;
  }
  out.push(text.slice(end));
  return out;
}

function anchor(href: string, label: string): HTMLAnchorElement {
  const inApp = href.startsWith("#/");
  return element("a", inApp ? { href } : { href, rel: "noopener", target: "_blank" }, label);
}
