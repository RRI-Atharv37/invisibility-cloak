import cookies from "../../../legal/COOKIES.md?raw";
import privacy from "../../../legal/PRIVACY.md?raw";
import terms from "../../../legal/TERMS.md?raw";
import { renderMarkdown } from "../legal/markdown";
import { element } from "./dom";

const PAGES: Record<string, string> = {
  "#/privacy": privacy,
  "#/cookies": cookies,
  "#/terms": terms,
};

/** The policy page for a URL hash, or null if the hash is not one. */
export function legalPage(hash: string): HTMLElement | null {
  const markdown = PAGES[hash];
  if (markdown === undefined) return null;
  const article = element(
    "article",
    { class: "legal" },
    element("a", { href: "#/" }, "Back to the demo"),
  );
  renderMarkdown(markdown, article);
  return article;
}
